"""Train and test the six dispatch methods using the stage-four frozen protocol."""

import argparse
import hashlib
import json
from pathlib import Path
import random
from time import process_time

from evaluation import LEARNED_METHODS, METHODS
from learner import ALL_FEATURES, QUEUE_FEATURES, fit_bins, train
from pilot import Sheet, check_config, score, summarize, write_csv, write_json
from simulator import RULES
from workload import generate_sheet


ROOT = Path(__file__).resolve().parent
FROZEN_CONFIG = ROOT / "outputs" / "pilot" / "frozen_config.json"


def fit_models(config):
    models = {}
    episodes = config["selected_episodes"]
    duration = config["peak_durations"][config["training_regime"]]
    for seed in config["formal_training_seeds"]:
        rng = random.Random(seed)
        sheets = [generate_sheet(rng, config["workload"], duration)[0] for _ in range(episodes)]
        cuts = fit_bins(sheets[:config["bin_fit_sheets"]])
        policy_seed = seed + config["policy_seed_offset"]
        for method in LEARNED_METHODS:
            history = method == "with_history"
            features = ALL_FEATURES if history else QUEUE_FEATURES
            table, _ = train(sheets, cuts, history, policy_seed, late_penalty=config["late_penalty"])
            models[method, seed] = {
                "model": method, "episodes": episodes, "workload_seed": seed, "policy_seed": policy_seed,
                "actions": list(RULES), "features": list(features), **config["learning"],
                "short_job_duration": 1, "late_penalty": config["late_penalty"],
                "arrival_window_ticks": config["history_window"] if history else None,
                "bin_fit_sheets": config["bin_fit_sheets"],
                "bins": {feature: cuts[feature] for feature in features},
                "bin_usage": "Features follow the order above. Each cut is an inclusive upper bound.",
                "q_table": dict(sorted(table.items())),
            }
    return models


def test_models(config, models):
    runs = []
    horizon = config["workload"]["horizon"]
    split = config["reserved_test"]
    for regime, first_seed in split["first_seed"].items():
        for seed in range(first_seed, first_seed + split["per_regime"]):
            jobs, start, end = generate_sheet(random.Random(seed), config["workload"], config["peak_durations"][regime])
            sheet = Sheet(regime, seed, jobs, start, end)
            for method in METHODS:
                seeds = config["formal_training_seeds"] if method in LEARNED_METHODS else [None]
                for training_seed in seeds:
                    model = models.get((method, training_seed), {})
                    metrics, _ = score(config, sheet, method, config["selected_threshold"],
                                       table=model.get("q_table"), cuts=model.get("bins"))
                    job_count = metrics["jobs"]
                    runs.append({
                        "regime": regime, "sheet_seed": seed, "peak_start": start, "peak_end": end,
                        "method": method, "training_seed": training_seed, **metrics,
                        "window_late_cost": config["late_penalty"] * metrics["window_late_jobs"],
                        "mean_wait_per_job": metrics["full_wait"] / job_count if job_count else None,
                        "late_job_rate": metrics["full_late_jobs"] / job_count if job_count else None,
                        "throughput_per_tick": metrics["completed_by_horizon"] / horizon,
                    })
    return runs


def run(output: Path):
    config = json.loads(FROZEN_CONFIG.read_text(encoding="utf-8"))
    check_config(config)
    if (config["selected_threshold"] not in config["threshold_candidates"]
            or config["selected_episodes"] not in config["training_candidates"]):
        raise ValueError("The published stage-four choices must be members of the frozen candidate sets.")
    started = process_time()
    models = fit_models(config)
    trained = process_time()
    runs = test_models(config, models)
    summary = summarize(config, runs)
    evaluated = process_time()

    model_dir = output / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    for (method, seed), payload in models.items():
        write_json(model_dir / f"{method}_{seed}.json", payload)
    write_csv(output / "results.csv", runs)
    write_csv(output / "summary.csv", summary)
    # The semantic fingerprint is stable across Git checkouts with different line endings.
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    manifest = {
        "source_protocol": FROZEN_CONFIG.relative_to(ROOT).as_posix(),
        "canonical_protocol_sha256": hashlib.sha256(canonical).hexdigest(),
        "training_sheets_per_model": config["selected_episodes"],
        "formal_training_seeds": config["formal_training_seeds"], "switch_threshold": config["selected_threshold"],
        "models": len(models), "distinct_test_sheets": len({r["sheet_seed"] for r in runs}),
        "baseline_runs": sum(r["training_seed"] is None for r in runs),
        "learned_runs": sum(r["training_seed"] is not None for r in runs),
        "training_cpu_seconds": trained - started, "evaluation_cpu_seconds": evaluated - trained,
    }
    write_json(output / "manifest.json", manifest)
    print(f"{len(models)} models, {manifest['distinct_test_sheets']} test sheets, "
          f"{len(runs)} runs. Wrote formal results to {output}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "formal")
    run(parser.parse_args().output)
