"""Descriptive crossed bootstrap for history gains on the shared held-out workloads."""

import argparse
import csv
from math import floor
from pathlib import Path
import random
from statistics import mean


ROOT = Path(__file__).resolve().parent
REGIMES = ("short", "familiar", "long")


def read_pairs(path):
    models = ("queue_only", "with_history")
    costs = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["method"] not in models:
                continue
            key = (row["regime"], int(row["training_seed"]), int(row["sheet_seed"]), row["method"])
            if key in costs:
                raise ValueError(f"Duplicate observation: {key}")
            costs[key] = int(row["window_cost"])
    seeds = sorted({k[1] for k in costs})
    matrices = {}
    for regime in REGIMES:
        sheets = sorted({k[2] for k in costs if k[0] == regime})
        if not sheets:
            raise ValueError(f"No observations for {regime}")
        # Full indexing intentionally rejects incomplete pairs or an unbalanced grid.
        matrices[regime] = [
            [costs[regime, s, j, models[0]] - costs[regime, s, j, models[1]] for j in sheets]
            for s in seeds
        ]
    return matrices


def percentile(ordered, probability):
    position = (len(ordered) - 1) * probability
    lower = floor(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (position - lower) * (ordered[upper] - ordered[lower])


def run(results, output, repeats=5000, seed=2756):
    matrices = read_pairs(results)
    seed_count = len(matrices["short"])
    point = {regime: mean(mean(row) for row in matrix) for regime, matrix in matrices.items()}
    interaction = "long_minus_short"
    point[interaction] = point["long"] - point["short"]
    rng = random.Random(seed)
    draws = {key: [] for key in point}
    for _ in range(repeats):
        # The same fitted policy occurs on multiple sheets and in all three regimes.
        # Each sheet, in turn, was replayed by every fitted policy.
        sampled_seeds = rng.choices(range(seed_count), k=seed_count)
        for regime, matrix in matrices.items():
            n = len(matrix[0])
            sheets = rng.choices(range(n), k=n)
            total = sum(matrix[s][j] for s in sampled_seeds for j in sheets)
            draws[regime].append(total / (seed_count * n))
        draws[interaction].append(draws["long"][-1] - draws["short"][-1])
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("contrast", "mean_gain", "low_95", "high_95", "resamples", "bootstrap_seed"))
        for key, estimate in point.items():
            ordered = sorted(draws[key])
            writer.writerow((key, estimate, percentile(ordered, .025), percentile(ordered, .975), repeats, seed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "outputs/formal/results.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/analysis/uncertainty.csv")
    args = parser.parse_args()
    run(args.results, args.output)
