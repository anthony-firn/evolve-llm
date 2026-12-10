#!/usr/bin/env python3
"""Confidence intervals for the agent benchmark, from the per-task results already on disk.

Everything here is a percentile bootstrap over items (the benchmark's tasks): resample the items
with replacement, recompute the number, and take the 2.5th and 97.5th percentiles. The random
generator is seeded, so the same results always give the same intervals. Nothing here widens or
narrows an interval: the level is 95% and the resample count is fixed.

A paired comparison resamples the same items for both systems, so a task that is hard for both
moves them together.

The intervals describe which tasks were drawn, not run-to-run noise: the benchmark runs each task
once per wording at temperature 0, so repeats do not exist.
"""
import random
import statistics

SEED = 1
RESAMPLES = 10000
LEVEL = 0.95


def percentile(sorted_values, q):
    """Linear-interpolated percentile (q in 0..1) of an ascending list."""
    pos = q * (len(sorted_values) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def bootstrap(items, stat, resamples=RESAMPLES, seed=SEED, level=LEVEL):
    """(low, high) of `stat` over `items`, resampling items with replacement."""
    if not items:
        raise ValueError("no items")
    rng = random.Random(seed)
    n = len(items)
    draws = sorted(stat([items[rng.randrange(n)] for _ in range(n)]) for _ in range(resamples))
    tail = (1 - level) / 2
    return percentile(draws, tail), percentile(draws, 1 - tail)


def mean(values):
    return sum(values) / len(values)


def rate_interval(passes, **kw):
    """Share of items passed, with its interval. `passes` is a list of 0/1 per item."""
    return mean(passes), *bootstrap(list(passes), mean, **kw)


def median_interval(values, **kw):
    return statistics.median(values), *bootstrap(list(values), statistics.median, **kw)


def paired_difference(a, b, **kw):
    """mean(a) - mean(b) with an interval, where a[i] and b[i] are the same item for two systems."""
    if len(a) != len(b):
        raise ValueError("paired lists must be the same length")
    diffs = [x - y for x, y in zip(a, b)]
    return mean(diffs), *bootstrap(diffs, mean, **kw)


def zero_failure_bound(n, level=LEVEL):
    """When all n items pass, the bootstrap interval is a single point. The exact lower bound on the
    true pass rate that still has a 5% chance of giving n passes out of n is (1 - level)^(1/n)."""
    return (1 - level) ** (1 / n)
