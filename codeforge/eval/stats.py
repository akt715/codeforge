"""Small-sample statistics for the aggregation layer.

Standard library only, and deliberately so: every number a run summary shows is
computed by a function in this file, so a disputed pass rate can be traced to
twenty lines of arithmetic instead of to a dependency's release notes.

The whole module is written for the sample size an eval suite actually has.
Twenty to two hundred cases is not the regime where the normal approximation
behaves — it is exactly the regime where it produces a confidence interval with
a negative lower bound, or a zero-width interval at 100%, and quietly tells the
reader that a 20-for-20 run is proof of perfection. Hence `wilson_interval`,
and hence the fact that `summarize` reports p10/p90 alongside the mean: a mean
of 0.8 built from twenty 0.8s and a mean of 0.8 built from sixteen 1.0s and
four 0.0s are different systems, and only the spread tells them apart.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

from codeforge.eval.types import MetricSummary

__all__ = ["mean", "median", "stdev", "percentile", "wilson_interval", "summarize"]


def mean(xs: Sequence[float]) -> float:
    """Arithmetic mean; 0.0 on empty input.

    Every function here returns 0.0 rather than raising on empty input because
    the caller is a summary builder running over a metric that may legitimately
    have been skipped on every case. An exception there would take down the
    whole run report over an absence of data, which is information, not a fault.
    """
    xs = [float(x) for x in xs]
    return sum(xs) / len(xs) if xs else 0.0


def median(xs: Sequence[float]) -> float:
    """Middle value, averaging the two middles for even n. 0.0 on empty input.

    Reported next to the mean because judge-backed scores are lumpy — a couple
    of hard zeros drag a mean well below where most cases actually sit, and the
    gap between the two numbers is the fastest read on whether a regression is
    broad or concentrated in a few cases.
    """
    ys = sorted(float(x) for x in xs)
    n = len(ys)
    if not n:
        return 0.0
    mid = n // 2
    return ys[mid] if n % 2 else (ys[mid - 1] + ys[mid]) / 2.0


def stdev(xs: Sequence[float]) -> float:
    """Sample standard deviation (n-1 denominator); 0.0 for n < 2.

    The sample form, not the population form: the cases in a dataset are a
    sample of the inputs the system will see, and the n-1 denominator is the
    unbiased estimate of the spread of that wider population. At n=20 the two
    differ by about 2.5%, which is small but free to get right.
    """
    ys = [float(x) for x in xs]
    n = len(ys)
    if n < 2:
        return 0.0
    m = sum(ys) / n
    return math.sqrt(sum((y - m) ** 2 for y in ys) / (n - 1))


def percentile(xs: Sequence[float], p: float) -> float:
    """The p-th percentile (0-100) by linear interpolation between closest ranks.

    Interpolating rather than picking a nearest element matters at eval sample
    sizes: with 12 scores there is no element sitting at the 90th percentile, and
    rounding to one makes p90 jump discontinuously as a single case flips. `p`
    is clamped into 0-100 rather than rejected, so a caller passing 101 gets the
    maximum instead of an exception inside a report builder.
    """
    ys = sorted(float(x) for x in xs)
    if not ys:
        return 0.0
    if len(ys) == 1:
        return ys[0]
    p = min(max(float(p), 0.0), 100.0)
    rank = (p / 100.0) * (len(ys) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return ys[int(rank)]
    return ys[lo] + (ys[hi] - ys[lo]) * (rank - lo)


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion — the honest bar on a pass rate.

    The textbook interval, `p ± z·sqrt(p(1-p)/n)`, is wrong in the two places an
    eval suite lives. At 10/10 it has zero width, claiming certainty from ten
    observations; at 0/10 it does the same at the other end; and near either edge
    with small n it produces bounds outside [0, 1], which are not probabilities.
    The Wilson interval is derived by inverting the score test instead of
    assuming the estimate is normally distributed, and it stays inside [0, 1] by
    construction and keeps a sensible non-zero width at 0% and 100% — the exact
    cases a 20-case suite hits constantly.

    Concretely, 10/10 gives roughly (0.72, 1.00) rather than (1.00, 1.00): ten
    passes are consistent with a true pass rate near 0.72, which is the point.

    `n == 0` returns (0.0, 1.0). No data constrains nothing, and reporting a
    tight interval around zero would be a lie about an empty measurement.
    """
    n = int(n)
    successes = int(successes)
    if n <= 0:
        return 0.0, 1.0
    successes = min(max(successes, 0), n)

    p = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n))
    return max(0.0, center - half), min(1.0, center + half)


def summarize(name: str, scores: Sequence[float], passes: Sequence[bool],
              threshold: float, *, skipped: int = 0) -> MetricSummary:
    """Build a `MetricSummary` from one metric's per-case values.

    `scores` and `passes` are the values from cases that were actually scored —
    skipped cases are counted separately in `skipped` and never enter the maths.
    Folding a skip in as a 0.0 would turn a judge outage into a quality
    regression, and folding it in as a 1.0 would hide a real one; excluding it
    and reporting the count is the only reading that stays true under both.
    """
    values = [float(s) for s in scores]
    flags = [bool(b) for b in passes]
    n_pass = sum(1 for b in flags if b)
    n_flags = len(flags)
    low, high = wilson_interval(n_pass, n_flags)

    return MetricSummary(
        name=name,
        n=len(values),
        skipped=int(skipped),
        mean=mean(values),
        median=median(values),
        stdev=stdev(values),
        p10=percentile(values, 10),
        p90=percentile(values, 90),
        pass_rate=(n_pass / n_flags) if n_flags else 0.0,
        pass_rate_low=low,
        pass_rate_high=high,
        threshold=float(threshold),
    )
