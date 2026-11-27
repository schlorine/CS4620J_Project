import random
import unittest

from workload import DEFAULT_WORKLOAD, generate_sheet


class WorkloadTests(unittest.TestCase):
    def test_announced_peak_matches_the_generator(self):
        settings = dict(
            DEFAULT_WORKLOAD, horizon=10, peak_start=[4, 4],
            low_arrival_rate=0, high_arrival_rate=1, durations=[2], allowances=[3],
        )
        jobs, start, end = generate_sheet(random.Random(7), settings, [3, 3])
        self.assertEqual((start, end), (4, 7))
        self.assertEqual([job.arrival for job in jobs], [4, 5, 6])
        self.assertEqual([job.deadline for job in jobs], [9, 10, 11])
