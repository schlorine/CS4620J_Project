"""Regression checks for scoring boundaries and frozen dispatch decisions."""

from copy import deepcopy
import unittest

from evaluation import evaluate
from simulator import Job


class EvaluationTests(unittest.TestCase):
    def test_window_wait_and_late_completion_use_separate_clocks(self):
        jobs = [
            Job("A", 0, 3, 2), Job("B", 1, 4, 6), Job("C", 2, 1, 8),
            Job("D", 3, 2, 5), Job("E", 6, 1, 7),
        ]
        metrics, records = evaluate(jobs, 3, window=4, horizon=7, late_penalty=5, method="FIFO")
        self.assertEqual([d.start for d in records], [0, 3, 7, 8, 10])
        # Window [3, 7): C, D and E wait 4, 4 and 1 ticks. Only A finishes late
        # inside the window. B finishes late at 7, excluded from both window and throughput.
        self.assertEqual(metrics, {
            "window_wait": 9, "window_late_jobs": 1, "window_cost": 14, "jobs": 5,
            "full_wait": 16, "full_late_jobs": 4, "completed_by_horizon": 1,
            "multi_queue_decisions": 3, "rule_disagreements": 3, "max_queue": 3,
        })

    def test_frozen_policy_uses_its_table_and_preserves_inputs(self):
        jobs = [Job("A", 0, 4, 9), Job("B", 0, 1, 9)]
        for method in ("queue_only", "with_history"):
            with self.subTest(method=method):
                cuts = {"queue_length": [1], "min_slack": [], "short_share": []}
                state = "1,0,0"
                if method == "with_history":
                    cuts["arrival_rate"] = []
                    state += ",0"
                table = {state: {"SPT": 1.0, "FIFO": -1.0, "EDF": -1.0}}
                before = deepcopy((cuts, table))
                options = dict(method=method, window=3, horizon=10, late_penalty=5,
                               table=table, cuts=cuts)
                _, early = evaluate(jobs, 0, **options)
                _, later = evaluate(jobs, 3, **options)
                self.assertEqual(early, later)
                self.assertEqual([d.job_id for d in early], ["B", "A"])
                self.assertEqual([d.rule for d in early], ["SPT", "FIFO"])
                self.assertEqual((cuts, table), before)

    def test_tied_rules_on_multiple_jobs_are_not_disagreements(self):
        jobs = [Job("B", 0, 1, 6), Job("A", 0, 1, 6)]
        metrics, records = evaluate(jobs, 0, window=2, horizon=10, late_penalty=5, method="SWITCH")
        self.assertEqual([d.job_id for d in records], ["A", "B"])
        self.assertEqual(metrics["multi_queue_decisions"], 1)
        self.assertEqual(metrics["rule_disagreements"], 0)


if __name__ == "__main__":
    unittest.main()
