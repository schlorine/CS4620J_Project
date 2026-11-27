"""Evaluate a frozen dispatch policy on one workload with a known peak onset."""

from collections.abc import Iterable

from learner import QTable, encode, greedy_rule, observe
from simulator import Dispatch, Job, POLICIES, QueueSimulator, RULES, choose_job


LEARNED_METHODS = ("queue_only", "with_history")
METHODS = (*POLICIES, *LEARNED_METHODS)


def evaluate(
    jobs: Iterable[Job],
    peak_start: int,
    *,
    window: int,
    horizon: int,
    late_penalty: int,
    method: str,
    threshold: int = 2,
    table: QTable | None = None,
    cuts: dict | None = None,
) -> tuple[dict[str, int], list[Dispatch]]:
    """Return raw counts and a full dispatch trace, including jobs drained after horizon.

    Waiting is charged during [arrival, start); a late penalty is charged at finish.
    The peak onset and scoring window are evaluation metadata, invisible to policies.
    """
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}")
    if window < 1 or horizon < 1 or peak_start < 0:
        raise ValueError("window and horizon must be positive; peak_start must be nonnegative")
    learned = method in LEARNED_METHODS
    if learned and (table is None or cuts is None):
        raise ValueError("a learned method requires a fitted Q table and feature cut points")

    env = QueueSimulator(jobs, late_penalty=late_penalty)
    records = []
    multi_queue_decisions = rule_disagreements = max_queue = 0
    window_wait = window_late_jobs = 0
    window_end = peak_start + window
    while not env.done:
        waiting = env.waiting
        max_queue = max(max_queue, len(waiting))
        if len(waiting) > 1:
            multi_queue_decisions += 1
            choices = {choose_job(waiting, rule).job_id for rule in RULES}
            rule_disagreements += len(choices) > 1
        rule = method
        if learned:
            state = encode(observe(env, method == "with_history"), cuts)
            rule = greedy_rule(table, state)
        dispatch = env.step(rule, threshold)
        records.append(dispatch)

        arrival = dispatch.start - dispatch.wait
        overlap = min(dispatch.start, window_end) - max(arrival, peak_start)
        window_wait += max(0, overlap)
        window_late_jobs += dispatch.late and peak_start <= dispatch.finish < window_end

    metrics = {
        "window_wait": window_wait,
        "window_late_jobs": window_late_jobs,
        "window_cost": window_wait + late_penalty * window_late_jobs,
        "jobs": len(records),
        "full_wait": sum(d.wait for d in records),
        "full_late_jobs": sum(d.late for d in records),
        "completed_by_horizon": sum(d.finish < horizon for d in records),
        "multi_queue_decisions": multi_queue_decisions,
        "rule_disagreements": rule_disagreements,
        "max_queue": max_queue,
    }
    return metrics, records
