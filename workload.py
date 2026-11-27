"""Generate a single, exogenous arrival trace with one temporary high-load period."""

import random

from simulator import Job


DEFAULT_WORKLOAD = {
    "horizon": 250,
    "peak_start": [60, 100],
    "low_arrival_rate": 0.16,
    "high_arrival_rate": 0.48,
    "durations": [1, 4],
    "allowances": [2, 6, 10],
}
DEFAULT_PEAK_DURATION = (28, 36)


def generate_sheet(
    rng: random.Random, settings: dict, peak_duration: list[int] | tuple[int, int]
) -> tuple[list[Job], int, int]:
    """Return jobs and the true [peak_start, peak_end) interval for scoring only."""
    horizon = settings["horizon"]
    start_min, start_max = settings["peak_start"]
    length_min, length_max = peak_duration
    if not 0 <= start_min <= start_max < horizon or not 1 <= length_min <= length_max:
        raise ValueError("peak starts must be in the arrival horizon and durations positive")
    low_rate = settings["low_arrival_rate"]
    high_rate = settings["high_arrival_rate"]
    if not (0 <= low_rate <= 1 and 0 <= high_rate <= 1):
        raise ValueError("arrival probabilities must be between 0 and 1")
    durations = settings["durations"]
    allowances = settings["allowances"]
    if not durations or any(type(value) is not int or value < 1 for value in durations):
        raise ValueError("durations must be a nonempty list of positive integers")
    if not allowances or any(type(value) is not int or value < 0 for value in allowances):
        raise ValueError("allowances must be a nonempty list of nonnegative integers")

    peak_start = rng.randint(start_min, start_max)
    peak_end = peak_start + rng.randint(length_min, length_max)
    jobs = []
    for tick in range(horizon):
        rate = high_rate if peak_start <= tick < peak_end else low_rate
        if rng.random() < rate:
            duration = rng.choice(durations)
            deadline = tick + duration + rng.choice(allowances)
            jobs.append(Job(f"J{len(jobs) + 1:03d}", tick, duration, deadline))
    return jobs, peak_start, peak_end
