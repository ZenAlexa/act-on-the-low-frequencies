"""Clopper-Pearson limits of a failure rate, the weights of the absolute and paired edges (Section 5.1)."""

import math


def binomial_tail_at_most(count: int, trials: int, probability: float) -> float:
    return math.fsum(
        math.comb(trials, index) * probability**index * (1 - probability) ** (trials - index)
        for index in range(count + 1)
    )


def clopper_pearson_upper(count: int, trials: int, error: float) -> float:
    """Upper limit of a failure rate after ``count`` failures in ``trials`` rollouts, one-sided error ``error``."""
    if trials == 0 or count == trials:
        return 1.0
    low, high = count / trials, 1.0
    for _ in range(60):
        middle = (low + high) / 2
        if binomial_tail_at_most(count, trials, middle) > error:
            low = middle
        else:
            high = middle
    return high


def clopper_pearson_lower(count: int, trials: int, error: float) -> float:
    """Lower limit of a failure rate after ``count`` failures in ``trials`` rollouts, one-sided error ``error``."""
    return 0.0 if count == 0 else 1.0 - clopper_pearson_upper(trials - count, trials, error)
