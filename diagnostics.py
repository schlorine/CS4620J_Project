"""Replay the frozen test policies to compare actual dispatches and illustrate one burst."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import random

from evaluation import LEARNED_METHODS, evaluate
from pilot import ROOT, write_csv
from simulator import RULES, choose_job
from workload import generate_sheet


def replay(jobs, onset, method, model, config, expected):
    metrics, records = evaluate(
        jobs, onset, window=config["scoring_window"], horizon=config["workload"]["horizon"],
        late_penalty=config["late_penalty"], method=method,
        table=model["q_table"], cuts=model["bins"],
    )
    for key, value in metrics.items():
        if value != int(expected[key]):
            raise ValueError(f"Replay differs from formal result for {method}, {key}.")
    return {r.start: r for r in records}


def compare_dispatches(jobs, queue, history, start, end):
    """Compare decisions only when both servers dispatch at the same clock time.

    A job belongs to the pre-dispatch queue if it has arrived and its service
    starts now or later. The two queues can differ following earlier decisions.
    """
    starts_q = {r.job_id: t for t, r in queue.items()}
    starts_h = {r.job_id: t for t, r in history.items()}
    same_queue = set()
    informative = set()
    different = set()
    joint = sorted(t for t in queue.keys() & history.keys() if start <= t < end)
    for tick in joint:
        available_q = [j for j in jobs if j.arrival <= tick <= starts_q[j.job_id]]
        available_h = [j for j in jobs if j.arrival <= tick <= starts_h[j.job_id]]
        if available_q != available_h:
            continue
        same_queue.add(tick)
        if len({choose_job(available_q, rule).job_id for rule in RULES}) > 1:
            informative.add(tick)
        if queue[tick].job_id != history[tick].job_id:
            different.add(tick)
    return same_queue, informative, different


def ledger(records):
    """Waiting is accrued over [arrival, start); lateness is charged at finish."""
    waits, penalties = Counter(), Counter()
    for d in records.values():
        waits.update(range(d.start - d.wait, d.start))
        penalties[d.finish] += d.late_cost
    return waits, penalties


def case_trace(jobs, onset, peak_end, sheet_seed, training_seed, queue, history, config):
    arrivals = Counter(j.arrival for j in jobs)
    h = config["history_window"]
    q_wait, q_late = ledger(queue)
    h_wait, h_late = ledger(history)
    last = max([config["workload"]["horizon"] - 1, onset + config["scoring_window"] - 1]
               + [r.finish for r in (*queue.values(), *history.values())])
    same, _, _ = compare_dispatches(jobs, queue, history, 0, last + 1)
    rows = []
    for t in range(last + 1):
        q = queue.get(t)
        hist = history.get(t)
        rows.append(dict(
            tick=t, peak_start=onset, peak_end=peak_end, training_seed=training_seed,
            sheet_seed=sheet_seed, arrival_rate=sum(arrivals[k] for k in range(t - h + 1, t + 1)) / h,
            queue_rule=q.rule if q else "", history_rule=hist.rule if hist else "",
            queue_job=q.job_id if q else "", history_job=hist.job_id if hist else "",
            queue_wait=q_wait[t], history_wait=h_wait[t], queue_late_cost=q_late[t],
            history_late_cost=h_late[t], queue_cost=q_wait[t] + q_late[t],
            history_cost=h_wait[t] + h_late[t], same_queue_decision=int(t in same),
        ))
    return rows


def run(formal_dir: Path, config_path: Path, output: Path):
    config = json.loads(config_path.read_text(encoding="utf-8"))
    seeds = config["formal_training_seeds"]
    models = {(seed, method): json.loads((formal_dir / "models" / f"{method}_{seed}.json")
                                         .read_text(encoding="utf-8"))
              for seed in seeds for method in LEARNED_METHODS}
    with (formal_dir / "results.csv").open(encoding="utf-8", newline="") as stream:
        observed = {(int(row["training_seed"]), int(row["sheet_seed"]), row["method"]): row
                    for row in csv.DictReader(stream) if row["method"] in LEARNED_METHODS}

    counts = []
    example = None
    fallback = None
    for regime, first in config["reserved_test"]["first_seed"].items():
        for sheet_seed in range(first, first + config["reserved_test"]["per_regime"]):
            jobs, onset, end = generate_sheet(random.Random(sheet_seed), config["workload"],
                                              config["peak_durations"][regime])
            for seed in seeds:
                queue, history = [
                    replay(jobs, onset, m, models[seed, m], config, observed[seed, sheet_seed, m])
                    for m in LEARNED_METHODS
                ]
                window_end = onset + config["scoring_window"]
                same, informative, changed = compare_dispatches(jobs, queue, history, onset, window_end)
                counts.append(dict(regime=regime, training_seed=seed, sheet_seed=sheet_seed,
                                   same_queue_dispatches=len(same), meaningful_choices=len(informative),
                                   different_jobs=len(changed)))
                # Determined by clock, candidate sets and choices, never by cost or its sign.
                if regime == "short" and seed == seeds[0] and example is None:
                    if fallback is None or changed:
                        candidate = (jobs, onset, end, sheet_seed, seed, queue, history)
                        if changed:
                            example = candidate
                        else:
                            fallback = candidate
    picked = example if example is not None else fallback
    rows = case_trace(*picked, config)
    _, onset, _, sheet_seed, seed, _, _ = picked
    for method, prefix in zip(LEARNED_METHODS, ("queue", "history")):
        total = sum(r[f"{prefix}_cost"] for r in rows if onset <= r["tick"] < onset + config["scoring_window"])
        if total != int(observed[seed, sheet_seed, method]["window_cost"]):
            raise ValueError("Per-tick cost differs from the archived paired window cost.")
    output.mkdir(exist_ok=True, parents=True)
    write_csv(output / "case_trace.csv", rows)
    write_csv(output / "decision_diagnostics.csv", counts)
    print(f"Replayed {len(counts)} model pairs. Case: sheet {sheet_seed}, training seed {seed}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formal", type=Path, default=ROOT / "outputs" / "formal")
    parser.add_argument("--config", type=Path, default=ROOT / "outputs" / "pilot" / "frozen_config.json")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "analysis")
    args = parser.parse_args()
    run(args.formal, args.config, args.output)
