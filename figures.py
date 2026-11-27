"""Render the two stage-six figures from archived formal results and the replay ledger."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from pilot import ROOT, write_csv
from uncertainty import REGIMES, read_pairs


QUEUE, HISTORY, INK = "#355774", "#AF512A", "#23313B"


def paired_figure(formal_dir, analysis_dir, config):
    path = formal_dir / "results.csv"
    matrices = read_pairs(path)
    with path.open(encoding="utf-8", newline="") as stream:
        seeds = sorted({int(r["training_seed"]) for r in csv.DictReader(stream) if r["training_seed"]})
    rows = []
    fig, ax = plt.subplots(figsize=(7.3, 4.3), layout="constrained")
    ax.axhline(0, color="#82939C", ls="--", lw=1, zorder=1)
    for x, regime in enumerate(REGIMES):
        values = [mean(r) for r in matrices[regime]]
        for i, (seed, val) in enumerate(zip(seeds, values, strict=True)):
            rows.append(dict(regime=regime, training_seed=seed, paired_sheets=len(matrices[regime][i]),
                             queue_minus_history=val))
            offset = (i - (len(seeds) - 1) / 2) * 0.06
            ax.scatter(x + offset, val, s=42, facecolors="white", edgecolors=QUEUE, lw=1.5, zorder=3)
        ax.plot([x - 0.22, x + 0.22], [mean(values)] * 2, color=HISTORY, lw=2.8, zorder=4)
    ax.set(xlim=(-0.48, 2.48), ylabel="Window cost: queue-only minus history",
           xticks=range(len(REGIMES)), xticklabels=[
               f"{r.capitalize()}\n{config['peak_durations'][r][0]}–{config['peak_durations'][r][1]} ticks"
               for r in REGIMES])
    ax.set_title("Does arrival history reduce scheduling cost?", loc="left", fontsize=15, weight="bold", pad=12)
    ax.legend(handles=[Line2D([], [], ls="", marker="o", markerfacecolor="white", markeredgecolor=QUEUE,
                               label="Training-seed mean"),
                       Line2D([], [], color=HISTORY, lw=2.8, label="Across-seed mean")],
              loc="lower left", fontsize=9)
    ax.grid(axis="y", color="#E4E9EB", zorder=0)
    ax.set_axisbelow(True)
    write_csv(analysis_dir / "paired_seed.csv", rows)
    return fig


def trace_figure(analysis_dir, config):
    with (analysis_dir / "case_trace.csv").open(encoding="utf-8", newline="") as stream:
        all_ticks = list(csv.DictReader(stream))
    first = all_ticks[0]
    onset, end = int(first["peak_start"]), int(first["peak_end"])
    cutoff = onset + config["scoring_window"]
    left, right = max(0, onset - 10), max(cutoff, end) + 10
    rows = [r for r in all_ticks if left <= int(r["tick"]) <= right]
    ticks = [int(r["tick"]) for r in rows]
    fig, axes = plt.subplots(3, 1, figsize=(8.3, 6.1), sharex=True)
    fig.subplots_adjust(left=.11, right=.965, bottom=.09, top=.885, hspace=.47)
    fig.suptitle(f"Short burst on test sheet {first['sheet_seed']}  ·  training seed {first['training_seed']}",
                 fontsize=14, weight="bold")
    for ax in axes:
        ax.axvspan(onset, end, color="#E0ECE7", zorder=0)
        ax.axvline(cutoff, ymax=.67, ls=":", lw=1.2, color="#63747C", zorder=1)
        ax.set_xlim(left, right)
    top, middle, bottom = axes
    workload = config["workload"]
    true_p = [workload["high_arrival_rate"] if onset <= t < end else workload["low_arrival_rate"] for t in ticks]
    top.step(ticks, true_p, where="post", color="#537A65", lw=1.6, ls="--", label="Generator probability")
    top.step(ticks, [float(r["arrival_rate"]) for r in rows], where="post", color=INK,
             lw=1.8, label=f"Observed ({config['history_window']}-tick window)")
    top.set(ylabel="Arrivals / tick", ylim=(0, max(.6, max(true_p) + .05)))
    top.legend(loc="upper right", ncols=2, fontsize=8.5)
    top.set_title("Arrival signal", loc="left", fontsize=11, weight="bold")
    rules = ("FIFO", "SPT", "EDF")
    styles = [("queue", "Queue-only", QUEUE, "o", -.13), ("history", "History", HISTORY, "x", .13)]
    for prefix, label, color, marker, offset in styles:
        decisions = [r for r in rows if r[f"{prefix}_rule"]]
        middle.scatter([int(r["tick"]) for r in decisions],
                       [rules.index(r[f"{prefix}_rule"]) + offset for r in decisions],
                       s=26, color=color, marker=marker, label=label)
    middle.set(yticks=(0, 1, 2), yticklabels=rules, ylim=(-.55, 2.75))
    middle.set_title("Rule selected when the server is free", loc="left", fontsize=11, weight="bold")
    middle.legend(loc="upper right", ncols=2, fontsize=8.5)
    bottom.step(ticks, [int(r["queue_cost"]) for r in rows], where="post",
                color=QUEUE, lw=2.6, label="Queue-only")
    bottom.step(ticks, [int(r["history_cost"]) for r in rows], where="post",
                color=HISTORY, ls="--", lw=1.6, label="History")
    bottom.set_title("Waiting plus late-job penalties each tick", loc="left", fontsize=11, weight="bold")
    bottom.set(ylabel="Cost / tick", xlabel="Simulation tick")
    bottom.legend(loc="upper right", ncols=2, fontsize=8.5)
    return fig


def run(formal_dir, analysis_dir, protocol):
    config = json.loads(protocol.read_text(encoding="utf-8"))
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": INK, "text.color": INK, "font.size": 10,
                         "legend.facecolor": "white", "legend.edgecolor": "none", "legend.framealpha": 1.0})
    analysis_dir.mkdir(parents=True, exist_ok=True)
    for name, fig in [("paired_effect", paired_figure(formal_dir, analysis_dir, config)),
                      ("case_trace", trace_figure(analysis_dir, config))]:
        fig.savefig(analysis_dir / f"{name}.png", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formal-dir", type=Path, default=ROOT / "outputs/formal")
    parser.add_argument("--analysis-dir", type=Path, default=ROOT / "outputs/analysis")
    parser.add_argument("--config", type=Path, default=ROOT / "outputs/pilot/frozen_config.json")
    args = parser.parse_args()
    run(args.formal_dir, args.analysis_dir, args.config)
