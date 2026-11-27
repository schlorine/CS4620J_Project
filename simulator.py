"""A single, non-preemptive server. One clock tick is one unit of time."""

import argparse
from bisect import bisect_right
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


RULES = ("FIFO", "SPT", "EDF")
POLICIES = (*RULES, "SWITCH")


def _check_integer(name: str, value: int, minimum: int) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")


@dataclass(frozen=True)
class Job:
    job_id: str
    arrival: int
    duration: int
    deadline: int

    def __post_init__(self) -> None:
        if not isinstance(self.job_id, str) or not self.job_id.strip():
            raise ValueError("job_id must be a non-empty string")
        _check_integer("arrival", self.arrival, 0)
        _check_integer("duration", self.duration, 1)
        _check_integer("deadline", self.deadline, 0)


def choose_job(waiting: Sequence[Job], rule: str) -> Job:
    """Select from a nonempty queue already ordered by (arrival, job_id)."""
    if rule == "FIFO":
        return waiting[0]
    if rule == "SPT":
        return min(waiting, key=lambda job: job.duration)
    if rule == "EDF":
        return min(waiting, key=lambda job: job.deadline)
    raise ValueError(f"unknown dispatch rule {rule!r}")


@dataclass(frozen=True)
class Dispatch:
    """wait belongs to the selected job; waiting_cost belongs to this interval."""

    job_id: str
    start: int
    finish: int
    wait: int
    late: bool
    rule: str
    waiting_cost: int
    late_cost: int

    @property
    def cost(self) -> int:
        return self.waiting_cost + self.late_cost


class QueueSimulator:
    """Each call to step assigns one waiting job, then advances to the next decision."""

    def __init__(self, jobs: Iterable[Job], available_at: int = 0, late_penalty: int = 5):
        _check_integer("available_at", available_at, 0)
        _check_integer("late_penalty", late_penalty, 0)
        self._jobs = sorted(jobs, key=lambda job: (job.arrival, job.job_id))
        if len({job.job_id for job in self._jobs}) != len(self._jobs):
            raise ValueError("job_id values must be unique")
        self._arrival_times = [job.arrival for job in self._jobs]
        self._next = 0  # Index of first job that has not arrived yet.
        self._waiting: list[Job] = []
        self._late_penalty = late_penalty
        self.now = available_at
        self._admit_through(self.now)
        self._skip_idle()
        # If the server starts busy, this cost precedes the agent's first action.
        self.initial_wait = sum(self.now - job.arrival for job in self._waiting)

    @property
    def waiting(self) -> tuple[Job, ...]:
        """All arrived, unstarted jobs at the current decision."""
        return tuple(self._waiting)

    @property
    def done(self) -> bool:
        return not self._waiting and self._next == len(self._jobs)

    def recent_arrivals(self, window: int) -> int:
        """Count all arrivals in (now - window, now], including jobs already served."""
        _check_integer("window", window, 1)
        left = bisect_right(self._arrival_times, self.now - window, hi=self._next)
        return self._next - left

    def _admit_through(self, time: int) -> None:
        while self._next < len(self._jobs) and self._jobs[self._next].arrival <= time:
            self._waiting.append(self._jobs[self._next])
            self._next += 1

    def _skip_idle(self) -> None:
        if not self._waiting and self._next < len(self._jobs):
            self.now = self._jobs[self._next].arrival
            self._admit_through(self.now)

    def step(self, rule: str, threshold: int = 2) -> Dispatch:
        if self.done:
            raise RuntimeError("there are no jobs left to dispatch")
        if rule not in POLICIES:
            raise ValueError(f"unknown rule {rule!r}, expected one of {POLICIES}")

        if rule == "SWITCH":
            if type(threshold) is not int:
                raise ValueError("threshold must be an integer number of ticks")
            slack = min(job.deadline - self.now - job.duration for job in self._waiting)
            rule = "EDF" if slack <= threshold else "SPT"

        chosen = choose_job(self._waiting, rule)
        self._waiting.remove(chosen)
        start = self.now
        finish = start + chosen.duration
        self._admit_through(finish)
        # Each job still waiting accrues cost from start or from its arrival, whichever
        # is later. A job arriving exactly at finish can be picked next and pays zero here.
        waiting_cost = sum(finish - max(start, job.arrival) for job in self._waiting)
        late = finish > chosen.deadline
        self.now = finish
        self._skip_idle()
        return Dispatch(
            job_id=chosen.job_id,
            start=start,
            finish=finish,
            wait=start - chosen.arrival,
            late=late,
            rule=rule,
            waiting_cost=waiting_cost,
            late_cost=self._late_penalty if late else 0,
        )


def read_jobs(path: Path) -> list[Job]:
    """Read an arrival list. A UTF-8 BOM, as written by some spreadsheet editors, is OK."""
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = {"job_id", "arrival", "duration", "deadline"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("CSV header must contain job_id,arrival,duration,deadline")
        jobs = []
        for row in reader:
            try:
                jobs.append(Job(
                    (row["job_id"] or "").strip(),
                    int(row["arrival"]), int(row["duration"]), int(row["deadline"]),
                ))
            except (TypeError, ValueError) as error:
                raise ValueError(f"{path}, CSV line {reader.line_num}: {error}") from error
        return jobs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", type=Path, help="CSV with job_id,arrival,duration,deadline")
    parser.add_argument("--rule", type=str.upper, choices=(*POLICIES, "ALL"), default="ALL")
    parser.add_argument("--available-at", type=int, default=0, help="first tick when the server is free")
    parser.add_argument("--late-penalty", type=int, default=5, help="cost per late completion")
    parser.add_argument("--threshold", type=int, default=2, help="SWITCH uses EDF at or below this slack")
    args = parser.parse_args()
    try:
        jobs = read_jobs(args.jobs)
        policies = POLICIES if args.rule == "ALL" else (args.rule,)
        for policy in policies:
            sim = QueueSimulator(jobs, args.available_at, args.late_penalty)
            print(f"\n{policy}  initial_wait={sim.initial_wait}")
            print("job_id\trule\tstart\tfinish\tjob_wait\tlate\tstep_wait\tstep_late")
            total_wait = sim.initial_wait
            late_jobs = 0
            while not sim.done:
                move = sim.step(policy, args.threshold)
                print(f"{move.job_id}\t{move.rule}\t{move.start}\t{move.finish}\t{move.wait}"
                      f"\t{int(move.late)}\t{move.waiting_cost}\t{move.late_cost}")
                total_wait += move.waiting_cost
                late_jobs += int(move.late)
            print(f"total_wait={total_wait}  late_jobs={late_jobs}"
                  f"  total_cost={total_wait + args.late_penalty * late_jobs}")
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
