"""Train two tabular rule selectors on identical practice workloads (Python 3.10+)."""

import argparse
from bisect import bisect_left
import csv
import json
from pathlib import Path
import random

from simulator import Job, QueueSimulator, RULES


WINDOW = 20
ALPHA = 0.2
GAMMA = 1.0
EPSILON = 0.2
QUEUE_FEATURES = ("queue_length", "min_slack", "short_share")
ALL_FEATURES = (*QUEUE_FEATURES, "arrival_rate")
QTable = dict[str, dict[str, float]]


def practice_jobs(rng: random.Random) -> list[Job]:
    """Draw one training sheet. No load labels or future arrivals reach the policy."""
    peak_start = rng.randint(60, 100)
    peak_end = peak_start + rng.randint(28, 36)
    jobs = []
    for tick in range(250):
        arrival_probability = 0.48 if peak_start <= tick < peak_end else 0.16
        if rng.random() < arrival_probability:
            duration = rng.choice((1, 4))
            deadline = tick + duration + rng.choice((2, 6, 10))
            jobs.append(Job(f"J{len(jobs) + 1:03d}", tick, duration, deadline))
    return jobs


def observe(env: QueueSimulator, include_history: bool) -> dict:
    """Use only what has been revealed at this decision time."""
    waiting = env.waiting
    observation = {
        "queue_length": len(waiting),
        "min_slack": min(job.deadline - env.now - job.duration for job in waiting),
        "short_share": sum(job.duration == 1 for job in waiting) / len(waiting),
    }
    if include_history:
        observation["arrival_rate"] = env.recent_arrivals(WINDOW) / WINDOW
    return observation


def fit_bins(training_sheets: list[list[Job]]) -> dict:
    """Fit common cut points from FIFO dispatch observations on training sheets only."""
    samples = {feature: [] for feature in ALL_FEATURES}
    for jobs in training_sheets:
        env = QueueSimulator(jobs)
        while not env.done:
            for feature, value in observe(env, True).items():
                samples[feature].append(value)
            env.step("FIFO")

    cuts = {}
    for feature, values in samples.items():
        if not values:
            raise ValueError("At least one training sheet must contain jobs.")
        values.sort()
        # Empirical thirds; merge tied boundaries and omit a useless cut at the maximum.
        last = len(values) - 1
        candidates = {values[last // 3], values[2 * last // 3]}
        cuts[feature] = sorted(value for value in candidates if value < values[-1])
    return cuts


def encode(observation: dict, cuts: dict) -> str:
    return ",".join(
        str(bisect_left(cuts[feature], value)) for feature, value in observation.items()
    )


def zero_row() -> dict[str, float]:
    return dict.fromkeys(RULES, 0.0)


def greedy_rule(table: QTable, state: str) -> str:
    """Read-only evaluation: ties and unseen states follow FIFO, SPT, EDF order."""
    values = table.get(state)
    if values is None:
        return RULES[0]
    return max(RULES, key=values.__getitem__)


def training_rule(table: QTable, state: str, rng: random.Random) -> tuple[str, bool]:
    values = table.get(state, zero_row())
    exploring = rng.random() < EPSILON
    best = max(values.values())
    candidates = RULES if exploring else [rule for rule in RULES if values[rule] == best]
    # Always consume one draw for the choice. The models' exploration coins stay paired
    # even when their learned values produce different numbers of tied actions.
    rule = candidates[int(rng.random() * len(candidates))]
    return rule, exploring


def update_q(table: QTable, state: str, rule: str, reward: int, next_state: str | None) -> dict:
    row = table.setdefault(state, zero_row())
    old_q = row[rule]
    next_best = 0.0
    if next_state is not None and next_state in table:
        next_best = max(table[next_state].values())
    target = reward + GAMMA * next_best
    new_q = old_q + ALPHA * (target - old_q)
    row[rule] = new_q
    return {"old_q": old_q, "next_best": next_best, "target": target, "new_q": new_q}


def train(training_sheets: list[list[Job]], cuts: dict, include_history: bool, policy_seed: int):
    rng = random.Random(policy_seed)
    table: QTable = {}
    final_updates = []
    model = "with_history" if include_history else "queue_only"
    for episode, jobs in enumerate(training_sheets, start=1):
        env = QueueSimulator(jobs)
        decision = 0
        while not env.done:
            decision += 1
            observation = observe(env, include_history)
            state = encode(observation, cuts)
            rule, exploring = training_rule(table, state, rng)
            dispatch = env.step(rule)
            reward = -dispatch.cost
            next_state = None if env.done else encode(observe(env, include_history), cuts)
            update = update_q(table, state, rule, reward, next_state)
            if episode == len(training_sheets):
                final_updates.append({
                    "model": model, "episode": episode, "decision": decision,
                    "start": dispatch.start, **observation, "state": state, "rule": rule,
                    "exploring": exploring, "job_id": dispatch.job_id, "finish": dispatch.finish,
                    "waiting_cost": dispatch.waiting_cost, "late_cost": dispatch.late_cost,
                    "reward": reward, "next_state": next_state, **update,
                })
    return table, final_updates


def run(episodes: int, seed: int, output: Path) -> None:
    workload_rng = random.Random(seed)
    training_sheets = [practice_jobs(workload_rng) for _ in range(episodes)]
    cuts = fit_bins(training_sheets)
    output.mkdir(parents=True, exist_ok=True)
    updates = []
    for model, include_history in (("queue_only", False), ("with_history", True)):
        # Use the same workload list and same sequence of exploration coins in both runs.
        policy_seed = seed + 1
        table, final_updates = train(training_sheets, cuts, include_history, policy_seed)
        updates.extend(final_updates)
        features = ALL_FEATURES if include_history else QUEUE_FEATURES
        payload = {
            "model": model, "episodes": episodes, "workload_seed": seed,
            "policy_seed": policy_seed, "actions": list(RULES), "features": list(features),
            "alpha": ALPHA, "gamma": GAMMA, "epsilon": EPSILON, "late_penalty": 5,
            "short_job_duration": 1, "arrival_window_ticks": WINDOW if include_history else None,
            "bins": {feature: cuts[feature] for feature in features},
            "bin_usage": "State uses features in the order above. Bin 0 has no lower bound; "
                         "each listed cut is an inclusive upper bound. The final bin is unbounded.",
            "q_table": dict(sorted(table.items())),
        }
        path = output / f"{model}_q.json"
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"{model}: {episodes} episodes; {len(table)} states -> {path}")

    columns = [
        "model", "episode", "decision", "start", *ALL_FEATURES, "state", "rule", "exploring",
        "job_id", "finish", "waiting_cost", "late_cost", "reward", "next_state",
        "old_q", "next_best", "target", "new_q",
    ]
    path = output / "last_episode_updates.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(updates)
    print(f"Last practice sheet: {len(training_sheets[-1])} jobs per model -> {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=24, help="shared training sheets (default: 24)")
    parser.add_argument("--seed", type=int, default=4620, help="workload random seed (default: 4620)")
    parser.add_argument("--output", type=Path, default=Path("outputs"), help="directory for Q tables and log")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be at least 1")
    run(args.episodes, args.seed, args.output)
