"""Tests for tools/bench_stats.py: the intervals are seeded, and they cover a known answer about 95% of the time.

    python3 tests/bench_stats_test.py
"""
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import bench_stats  # noqa: E402

TRIALS = 1000
RESAMPLES = 400  # fewer than the default to keep the test fast; the level stays 95%


def coverage(make_trial, truth):
    """Share of TRIALS simulated intervals that contain `truth`."""
    hits = 0
    for i in range(TRIALS):
        lo, hi = make_trial(random.Random(1000 + i))
        hits += lo <= truth <= hi
    return hits / TRIALS


class Intervals(unittest.TestCase):
    def test_mean_interval_covers_the_truth_about_95_percent(self):
        # 40 items from a normal distribution whose mean is exactly 5.
        def trial(rng):
            xs = [rng.gauss(5, 2) for _ in range(40)]
            return bench_stats.bootstrap(xs, bench_stats.mean, resamples=RESAMPLES, seed=7)
        c = coverage(trial, 5)
        # A percentile bootstrap at n=40 runs slightly under 95%; 1,000 trials give about +-1.4 points of noise.
        self.assertTrue(0.92 <= c <= 0.98, f"coverage {c:.3f}")

    def test_paired_interval_covers_the_true_difference_about_95_percent(self):
        # The same 40 items for two systems: a shared item effect (sd 3) plus each system's own noise; the true gap is 1.5.
        def trial(rng):
            item = [rng.gauss(0, 3) for _ in range(40)]
            a = [x + 1.5 + rng.gauss(0, 1) for x in item]
            b = [x + rng.gauss(0, 1) for x in item]
            _, lo, hi = bench_stats.paired_difference(a, b, resamples=RESAMPLES, seed=7)
            return lo, hi
        c = coverage(trial, 1.5)
        self.assertTrue(0.92 <= c <= 0.98, f"coverage {c:.3f}")

    def test_pairing_is_tighter_than_ignoring_it(self):
        rng = random.Random(3)
        item = [rng.gauss(0, 5) for _ in range(40)]
        a = [x + 1 + rng.gauss(0, 0.5) for x in item]
        b = [x + rng.gauss(0, 0.5) for x in item]
        _, plo, phi = bench_stats.paired_difference(a, b, resamples=RESAMPLES)
        lo_a, hi_a = bench_stats.bootstrap(a, bench_stats.mean, resamples=RESAMPLES)
        self.assertLess(phi - plo, hi_a - lo_a)

    def test_same_seed_same_interval_and_the_level_is_not_adjustable_by_data(self):
        xs = [1, 0, 1, 1, 0, 1, 1, 1, 0, 1]
        self.assertEqual(bench_stats.rate_interval(xs), bench_stats.rate_interval(xs))
        m, lo, hi = bench_stats.rate_interval(xs)
        self.assertEqual(m, 0.7)
        self.assertLessEqual(lo, m)
        self.assertGreaterEqual(hi, m)
        self.assertEqual(bench_stats.LEVEL, 0.95)

    def test_median_interval_and_edge_cases(self):
        m, lo, hi = bench_stats.median_interval([10, 20, 30, 40, 50])
        self.assertEqual(m, 30)
        self.assertTrue(10 <= lo <= 30 <= hi <= 50)
        self.assertEqual(bench_stats.rate_interval([1, 1, 1]), (1.0, 1.0, 1.0))
        with self.assertRaises(ValueError):
            bench_stats.bootstrap([], bench_stats.mean)
        with self.assertRaises(ValueError):
            bench_stats.paired_difference([1, 2], [1])

    def test_zero_failure_bound(self):
        self.assertAlmostEqual(bench_stats.zero_failure_bound(10), 0.7411, places=3)


if __name__ == "__main__":
    unittest.main()
