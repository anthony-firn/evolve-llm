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


def _binom_cdf(k, n, p):
    """P(X <= k) for X ~ Binomial(n, p)."""
    from math import comb
    return sum(comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k + 1))


def _solve(f, target):
    """The p in [0, 1] where the decreasing function f(p) crosses `target`."""
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) > target else (lo, mid)
    return (lo + hi) / 2


def clopper_pearson(k, n, level=LEVEL):
    """Exact two-sided interval for a pass rate: k passes out of n tasks. Coverage is at least `level` for every true rate."""
    a = (1 - level) / 2
    low = 0.0 if k == 0 else _solve(lambda p: _binom_cdf(k - 1, n, p), 1 - a)
    high = 1.0 if k == n else _solve(lambda p: _binom_cdf(k, n, p), a)
    return k / n, low, high


def one_sided_bound(k, n, level=LEVEL):
    """For k == n: the true rate is at least this (the exact one-sided bound). For k == 0: at most this, returned as the upper limit."""
    if k == n:
        return (1 - level) ** (1 / n)
    if k == 0:
        return 1 - (1 - level) ** (1 / n)
    raise ValueError("only for all-pass or all-fail")


def has_discordant(a, b):
    """True if some item differs between the two systems."""
    return any(x != y for x, y in zip(a, b))


def zero_failure_bound(n, level=LEVEL):
    """When all n items pass, the bootstrap interval is a single point. The exact lower bound on the
    true pass rate that still has a 5% chance of giving n passes out of n is (1 - level)^(1/n)."""
    return (1 - level) ** (1 / n)
