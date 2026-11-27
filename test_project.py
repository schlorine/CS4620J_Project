"""用手算值检查排队、计分以及决策时可见的信息。"""

import csv
import unittest
from pathlib import Path

from simulator import RULES, Job, QueueSimulator, read_jobs


EXAMPLES = Path(__file__).resolve().parent / "examples"


class SimulatorTests(unittest.TestCase):
    def test_three_rules_match_hand_calculation(self):
        jobs = read_jobs(EXAMPLES / "jobs.csv")
        with (EXAMPLES / "expected.csv").open(encoding="utf-8-sig", newline="") as source:
            expected = list(csv.DictReader(source))
        totals = {"FIFO": 25, "SPT": 15, "EDF": 16}
        for rule in RULES:
            with self.subTest(rule=rule):
                queue = QueueSimulator(jobs, available_at=5)
                self.assertEqual(queue.initial_wait, 11)
                records = []
                while not queue.done:
                    records.append(queue.step(rule))
                actual = [(r.job_id, r.start, r.finish, r.wait, r.late) for r in records]
                wanted = [
                    (r["job_id"], int(r["start"]), int(r["finish"]), int(r["wait"]),
                     bool(int(r["late"])))
                    for r in expected if r["rule"] == rule
                ]
                self.assertEqual(actual, wanted)
                self.assertEqual(queue.initial_wait + sum(r.cost for r in records), totals[rule])
                self.assertEqual(
                    queue.initial_wait + sum(r.waiting_cost for r in records),
                    sum(r.wait for r in records),
                )

    def test_nonpreemptive_service_and_arrivals_at_completion(self):
        queue = QueueSimulator([Job("A", 0, 4, 4), Job("B", 1, 2, 10), Job("C", 4, 1, 5)])
        first = queue.step("EDF")
        self.assertEqual((first.job_id, first.finish, first.late), ("A", 4, False))
        # B 等了第 1、2、3 拍，C 在 A 完工时刚到，目前还没有等待。
        self.assertEqual(first.waiting_cost, 3)
        second = queue.step("EDF")
        self.assertEqual((second.job_id, second.start, second.finish), ("C", 4, 5))
        self.assertEqual((second.waiting_cost, second.late_cost), (1, 0))
        self.assertEqual(queue.step("EDF").wait, 4)
        self.assertTrue(queue.done)

    def test_ties_use_arrival_then_job_id(self):
        jobs = [Job("A", 2, 1, 12), Job("Z", 1, 1, 12), Job("B", 1, 1, 12)]
        for rule in RULES:
            with self.subTest(rule=rule):
                queue = QueueSimulator(jobs, available_at=4)
                self.assertEqual([queue.step(rule).job_id for _ in jobs], ["B", "Z", "A"])

    def test_switch_threshold_includes_equality(self):
        # 第 5 拍，urgent 最多还能等两拍；short 可以等得更久。
        jobs = [Job("urgent", 0, 4, 11), Job("short", 1, 1, 16)]
        for threshold, rule, chosen in [(2, "EDF", "urgent"), (1, "SPT", "short")]:
            with self.subTest(threshold=threshold):
                dispatch = QueueSimulator(jobs, available_at=5).step("SWITCH", threshold=threshold)
                self.assertEqual((dispatch.rule, dispatch.job_id), (rule, chosen))

    def test_empty_queue_idle_gap_and_terminal_late_cost(self):
        self.assertTrue(QueueSimulator([]).done)
        queue = QueueSimulator([Job("now", 0, 1, 1), Job("later", 10, 2, 11)])
        self.assertEqual(queue.step("FIFO").cost, 0)
        self.assertEqual(queue.now, 10)
        last = queue.step("FIFO")
        self.assertEqual((last.waiting_cost, last.late_cost, last.cost), (0, 5, 5))
        self.assertTrue(queue.done)
        self.assertFalse(queue.waiting)

    def test_recent_arrivals_excludes_left_boundary_and_future(self):
        jobs = [Job("running", 1, 20, 30)]
        jobs += [Job(str(t), t, 1, 40) for t in (2, 20, 21, 22)]
        queue = QueueSimulator(jobs)
        self.assertEqual(queue.recent_arrivals(20), 1)
        queue.step("FIFO")
        self.assertEqual(queue.now, 21)
        self.assertEqual(queue.recent_arrivals(20), 3)
        self.assertEqual(queue.recent_arrivals(21), 4)  # Includes the finished job.
        self.assertEqual({j.job_id for j in queue.waiting}, {"2", "20", "21"})


class LearnerTests(unittest.TestCase):
    def test_observations_only_differ_by_recent_arrival_rate(self):
        from learner import observe

        # 最早到的任务已等待 22 拍，recent 的到达落在窗口里，future 仍未到达。
        queue = QueueSimulator(
            [Job("old", 0, 4, 40), Job("recent", 20, 1, 26), Job("future", 25, 1, 28)],
            available_at=22,
        )
        base = observe(queue, False)
        history = observe(queue, True)
        self.assertEqual(history.pop("arrival_rate"), 1 / 20)
        self.assertEqual(history, base)
        self.assertEqual(base["queue_length"], 2)
        self.assertEqual(base["min_slack"], 3)
        self.assertEqual(base["short_share"], 0.5)

    def test_update_bootstraps_only_on_nonterminal_steps(self):
        from learner import update_q

        table = {
            "current": {"FIFO": -4.0, "SPT": -7.0, "EDF": -9.0},
            "next": {"FIFO": -6.0, "SPT": -3.0, "EDF": -1.0},
        }
        update_q(table, "current", "FIFO", -2, "next")
        self.assertAlmostEqual(table["current"]["FIFO"], -3.8)
        update_q(table, "current", "SPT", -5, None)
        self.assertAlmostEqual(table["current"]["SPT"], -6.6)
        self.assertEqual(table["current"]["EDF"], -9)

    def test_greedy_policy_evaluates_without_modifying_the_table(self):
        from learner import greedy_rule

        table = {"known": {"FIFO": -1.0, "SPT": 0.0, "EDF": -4.0}}
        self.assertEqual(greedy_rule(table, "known"), "SPT")
        self.assertIn(greedy_rule(table, "new"), RULES)
        self.assertNotIn("new", table)

    def test_training_reward_matches_the_bill_for_both_policies(self):
        from learner import fit_bins, train

        jobs = [Job("A", 0, 3, 2), Job("B", 1, 1, 3), Job("C", 2, 1, 2)]
        sheets = [jobs]
        cuts = fit_bins(sheets)
        exploration = []
        for include_history in (False, True):
            _, log = train(sheets, cuts, include_history, policy_seed=42)
            rows = {r["job_id"]: r for r in log}
            self.assertEqual(set(rows), {j.job_id for j in jobs})
            total_wait = sum(rows[j.job_id]["start"] - j.arrival for j in jobs)
            late_count = sum(rows[j.job_id]["finish"] > j.deadline for j in jobs)
            self.assertEqual(-sum(r["reward"] for r in log), total_wait + 5 * late_count)
            self.assertIsNone(log[-1]["next_state"])
            self.assertEqual(log[-1]["target"], log[-1]["reward"])
            exploration.append([r["exploring"] for r in log])
        self.assertEqual(exploration[0], exploration[1])


if __name__ == "__main__":
    unittest.main()
