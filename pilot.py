"""Run the stage-four development experiment. Reserved test sheets stay ungenerated."""

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import random
from statistics import mean
from time import process_time

from evaluation import LEARNED_METHODS, METHODS, evaluate
from learner import ALPHA, EPSILON, GAMMA, WINDOW, fit_bins, train
from simulator import Job
from workload import generate_sheet


ROOT = Path(__file__).resolve().parent


@dataclass
class Sheet:
    regime: str
    seed: int
    jobs: list[Job]
    start: int
    end: int


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def check_config(c):
    if c["history_window"] != WINDOW or c["learning"] != dict(alpha=ALPHA, gamma=GAMMA, epsilon=EPSILON):
        raise ValueError("The stage-four protocol must match the learner constants.")
    sizes = c["training_candidates"]
    if not sizes or len(set(sizes)) != len(sizes) or not 0 < c["bin_fit_sheets"] <= min(sizes):
        raise ValueError("Training sizes must be distinct and cover the initial bin-fitting sheets.")
    if not c["threshold_candidates"] or c["relative_tolerance"] < 0:
        raise ValueError("Threshold candidates and a non-negative tolerance are required.")
    used = []
    for seed in c["pilot_training_seeds"] + c["formal_training_seeds"]:
        used.extend((seed, seed + c["policy_seed_offset"]))
    for split in ("tuning", "pilot_validation", "reserved_test"):
        settings = c[split]
        if settings["per_regime"] < 1 or set(settings["first_seed"]) != set(c["peak_durations"]):
            raise ValueError(f"Invalid seed plan for {split}.")
        for base in settings["first_seed"].values():
            used.extend(range(base, base + settings["per_regime"]))
    if len(set(used)) != len(used):
        raise ValueError("Training, action and evaluation seed ranges must be disjoint.")


def development_sheets(c, split):
    if split not in ("tuning", "pilot_validation"):
        raise ValueError("Only development splits are used in the pilot.")
    sheets = []
    for regime, first in c[split]["first_seed"].items():
        for seed in range(first, first + c[split]["per_regime"]):
            jobs, start, end = generate_sheet(random.Random(seed), c["workload"], c["peak_durations"][regime])
            sheets.append(Sheet(regime, seed, jobs, start, end))
    return sheets


def score(c, sheet, method, threshold=2, table=None, cuts=None):
    return evaluate(sheet.jobs, sheet.start, window=c["scoring_window"], horizon=c["workload"]["horizon"],
                    late_penalty=c["late_penalty"], method=method, threshold=threshold, table=table, cuts=cuts)


def tune(c, sheets):
    """Choose one threshold and one training size using the tuning split only."""
    tuning = []
    by_regime = {k: [s for s in sheets if s.regime == k] for k in c["peak_durations"]}
    threshold_scores = {}
    for threshold in c["threshold_candidates"]:
        costs = []
        for regime, group in by_regime.items():
            avg = mean(score(c, s, "SWITCH", threshold)[0]["window_cost"] for s in group)
            costs.append(avg)
            tuning.append(dict(method="SWITCH", threshold=threshold, episodes="", training_seed="",
                               regime=regime, mean_window_cost=avg))
        threshold_scores[threshold] = mean(costs)
    threshold = min(threshold_scores, key=lambda x: (threshold_scores[x], x))

    models = {}
    sizes = sorted(c["training_candidates"])
    train_cpu = dict.fromkeys(sizes, 0.0)
    prep_cpu = 0.0
    for seed in c["pilot_training_seeds"]:
        t = process_time()
        rng = random.Random(seed)
        duration = c["peak_durations"][c["training_regime"]]
        training = [generate_sheet(rng, c["workload"], duration)[0] for _ in range(max(sizes))]
        cuts = fit_bins(training[:c["bin_fit_sheets"]])
        prep_cpu += process_time() - t
        for size in sizes:
            for method in LEARNED_METHODS:
                t = process_time()
                table, _ = train(training[:size], cuts, method == "with_history",
                                 seed + c["policy_seed_offset"], late_penalty=c["late_penalty"])
                train_cpu[size] += process_time() - t
                models[size, seed, method] = (table, cuts)
                for regime, group in by_regime.items():
                    avg = mean(score(c, s, method, table=table, cuts=cuts)[0]["window_cost"] for s in group)
                    tuning.append(dict(method=method, threshold="", episodes=size, training_seed=seed,
                                       regime=regime, mean_window_cost=avg))
    # Compare each budget with the best budget for each model/regime, conservatively
    # scoring that combination by its worst training seed's mean cost.
    gaps = dict.fromkeys(sizes, 0.0)
    for method in LEARNED_METHODS:
        for regime in by_regime:
            worst = {size: max(r["mean_window_cost"] for r in tuning if r["method"] == method
                               and r["regime"] == regime and r["episodes"] == size) for size in sizes}
            best = min(worst.values())
            for size in sizes:
                # Use one cost unit as scale when the best cost is zero or close to it.
                gaps[size] = max(gaps[size], (worst[size] - best) / max(1.0, best))
    eligible = [size for size in sizes if gaps[size] <= c["relative_tolerance"]]
    chosen = min(eligible) if eligible else min(sizes, key=lambda size: (gaps[size], size))
    return threshold, chosen, models, tuning, gaps, train_cpu, prep_cpu


def tick_audit(sheet, records, c):
    """Independent ledger: enumerate waiting jobs and late completions at each tick."""
    starts = {r.job_id: r.start for r in records}
    rows = []
    for tick in range(sheet.start, sheet.start + c["scoring_window"]):
        waiting = [j.job_id for j in sheet.jobs if j.arrival <= tick < starts[j.job_id]]
        late = [r.job_id for r in records if r.finish == tick and r.late]
        rows.append(dict(sheet_seed=sheet.seed, method="FIFO", tick=tick, waiting_ids=" ".join(waiting),
                         late_ids=" ".join(late), wait=len(waiting), late_jobs=len(late),
                         cost=len(waiting) + c["late_penalty"] * len(late)))
    return rows


def validate(c, sheets, models, size, threshold):
    runs = []
    audit = []
    for sheet in sheets:
        for method in METHODS:
            seeds = c["pilot_training_seeds"] if method in LEARNED_METHODS else [None]
            for seed in seeds:
                table, cuts = models[size, seed, method] if seed is not None else (None, None)
                metrics, records = score(c, sheet, method, threshold, table, cuts)
                runs.append(dict(regime=sheet.regime, sheet_seed=sheet.seed, peak_start=sheet.start,
                                 peak_end=sheet.end, method=method, training_seed=seed, **metrics))
                if not audit and sheet.regime == c["training_regime"] and method == "FIFO":
                    audit = tick_audit(sheet, records, c)
                    totals = [sum(r[key] for r in audit) for key in ("wait", "late_jobs", "cost")]
                    if totals != [metrics[k] for k in ("window_wait", "window_late_jobs", "window_cost")]:
                        raise AssertionError("Per-tick and per-job window costs differ.")
    return runs, audit


def summarize(c, runs):
    summary = []
    for method in METHODS:
        for regime in c["peak_durations"]:
            rows = [r for r in runs if r["method"] == method and r["regime"] == regime]
            jobs = sum(r["jobs"] for r in rows)
            summary.append(dict(method=method, regime=regime, distinct_sheets=len({r["sheet_seed"] for r in rows}),
                                runs=len(rows), mean_window_cost=mean(r["window_cost"] for r in rows),
                                mean_window_wait=mean(r["window_wait"] for r in rows),
                                mean_window_late_jobs=mean(r["window_late_jobs"] for r in rows),
                                mean_wait_per_job=sum(r["full_wait"] for r in rows) / max(1, jobs),
                                late_job_rate=sum(r["full_late_jobs"] for r in rows) / max(1, jobs),
                                throughput_per_tick=mean(r["completed_by_horizon"] for r in rows) / c["workload"]["horizon"],
                                max_queue=max(r["max_queue"] for r in rows),
                                multi_queue_decisions=sum(r["multi_queue_decisions"] for r in rows),
                                rule_disagreements=sum(r["rule_disagreements"] for r in rows)))
    return summary


def run(config_path, output):
    started = process_time()
    c = json.loads(config_path.read_text(encoding="utf-8"))
    check_config(c)
    threshold, size, models, tuning, gaps, training_cpu, prep_cpu = tune(c, development_sheets(c, "tuning"))
    eval_start = process_time()
    runs, audit = validate(c, development_sheets(c, "pilot_validation"), models, size, threshold)
    eval_cpu = process_time() - eval_start
    summary = summarize(c, runs)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "tuning.csv", tuning)
    write_csv(output / "validation_runs.csv", runs)
    write_csv(output / "validation_summary.csv", summary)
    write_csv(output / "window_audit.csv", audit)
    write_json(output / "frozen_config.json", {**c, "selected_threshold": threshold, "selected_episodes": size,
                                              "max_relative_gaps_by_size": gaps})
    # Scale measured single-process CPU time (not elapsed wall time). Use the full
    # candidate-bank preparation time as a conservative allowance for one seed.
    pilot_seeds = len(c["pilot_training_seeds"])
    formal_seeds = len(c["formal_training_seeds"])
    train_est = (prep_cpu + training_cpu[size]) * formal_seeds / pilot_seeds
    formal_runs = ((len(METHODS) - len(LEARNED_METHODS) + formal_seeds * len(LEARNED_METHODS))
                   * len(c["peak_durations"]) * c["reserved_test"]["per_regime"])
    eval_est = eval_cpu * formal_runs / len(runs)
    timing = dict(pilot_cpu_seconds=process_time() - started, paired_training_cpu_seconds_by_size=training_cpu,
                  preparation_cpu_seconds=prep_cpu, pilot_validation_cpu_seconds=eval_cpu,
                  estimated_formal_training_cpu_seconds=train_est, estimated_formal_evaluation_cpu_seconds=eval_est,
                  estimated_formal_core_hours=(train_est + eval_est) / 3600, budget_core_hours=c["cpu_budget_core_hours"])
    write_json(output / "timing.json", timing)
    print(f"Selected SWITCH={threshold}, training sheets per policy={size}. "
          f"Wrote {len(runs)} validation runs to {output}.")
    print(f"Pilot CPU: {timing['pilot_cpu_seconds']:.2f} s. "
          f"Projected formal training and evaluation: {train_est + eval_est:.2f} CPU s.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "pilot")
    args = parser.parse_args()
    run(args.config, args.output)
