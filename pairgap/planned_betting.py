"""Planned-window GE-guided betting with exact solvency and outward grid inversion.

The Gaussian calculation proposes a predictable stake. Integer arithmetic owns
solvency, downward wealth rounding and threshold comparisons. Ordered composite
null tests give simultaneous coverage across the fixed candidate grid
(Proposition 15 of the paper).
"""

from fractions import Fraction
from math import ceil, exp, isfinite, log, pi, sqrt
from numbers import Integral
from statistics import NormalDist


class PlannedBetting:
    """Bound a [0,1] fixed conditional mean over a predeclared sample window.

    alpha is the error budget for each direction. Grid thresholds and horizon
    accounts are fixed before observations. The initial account mass is at most
    one. Each complete exact wealth update rounds downward to 80 binary places.
    The mean grid includes both support endpoints. Returned bounds retain the
    last consecutively rejected threshold from each support endpoint, including
    equality. A disconnected rejected grid region contributes through its
    contiguous prefix or suffix. An empty interval is explicit.

    Floating-point GE feedback affects power. Validity follows from predictable
    solvent stakes and the ordered composite-null construction.
    """

    quantum = 1 << 80

    def __init__(self, *, max_pairs: int, alpha: Fraction, grid):
        self.alpha = Fraction(alpha)
        self.grid = tuple(map(Fraction, grid))
        if (
            isinstance(max_pairs, bool)
            or not isinstance(max_pairs, Integral)
            or max_pairs < 1
            or not 0 < self.alpha < 1
            or len(self.grid) < 2
            or self.grid[0] != 0
            or self.grid[-1] != 1
            or any(a >= b for a, b in zip(self.grid, self.grid[1:], strict=False))
        ):
            raise ValueError("Declare a positive window, error in (0,1), and ordered support grid")
        self.max_pairs = max_pairs
        horizons = [min(5, max_pairs)]
        while horizons[-1] < max_pairs:
            horizons.append(min(max_pairs, (13 * horizons[-1] + 9) // 10))
        self.horizons = tuple(horizons)
        self.target = 1 / self.alpha
        self.target_units = ceil(self.target * self.quantum)
        initial = self.quantum // len(horizons)
        self.accounts = [[[initial] * len(horizons) for _ in self.grid] for _ in range(2)]
        self.rejected = [[False] * len(self.grid) for _ in range(2)]
        self.count = 0
        self.running_sum = 0.0
        self.squared_residual_sum = 0.0

    def update(self, value: Fraction) -> tuple[Fraction, Fraction]:
        """Consume one bounded observation after every current stake is predictable."""
        x = Fraction(value)
        if not 0 <= x <= 1 or self.count >= self.max_pairs:
            raise ValueError("Observation must lie in [0,1] within the predeclared window")
        variance = (0.25 + self.squared_residual_sum) / (self.count + 1)
        mean = (0.5 + self.running_sum) / (self.count + 1)
        for direction in range(2):
            for j, candidate in enumerate(self.grid):
                if self.rejected[direction][j]:
                    continue
                distance = candidate if direction == 0 else 1 - candidate
                increment = x - candidate if direction == 0 else candidate - x
                accounts = self.accounts[direction][j]
                for k, horizon in enumerate(self.horizons):
                    units = accounts[k]
                    if self.count >= horizon or units == 0 or units >= self.target_units:
                        continue
                    p = float(Fraction(units, self.quantum) * self.alpha)
                    # The target check is exact; float rounding can place p at one.
                    raw = 0.0
                    if 0 < p < 1:
                        z = NormalDist().inv_cdf(p)
                        raw = exp(-z * z / 2 - log(2 * pi) / 2 - log(p)) / sqrt(
                            (horizon - self.count) * variance
                        )
                    if not isfinite(raw) or raw < 0:
                        raise ArithmeticError("GE stake proposal must be finite and nonnegative")
                    stake = Fraction(raw)
                    if distance:
                        stake = min(stake, 1 / distance)
                    multiplier = 1 + stake * increment
                    accounts[k] = min(
                        self.target_units, units * multiplier.numerator // multiplier.denominator
                    )
                self.rejected[direction][j] = (
                    sum(accounts) * self.alpha.numerator >= self.quantum * self.alpha.denominator
                )
        self.count += 1
        self.running_sum += float(x)
        self.squared_residual_sum += (float(x) - mean) ** 2
        return self.interval()

    def interval(self) -> tuple[Fraction, Fraction]:
        lower, upper = Fraction(0), Fraction(1)
        for candidate, rejected in zip(self.grid, self.rejected[0], strict=True):
            if not rejected:
                break
            lower = candidate
        for candidate, rejected in zip(
            reversed(self.grid), reversed(self.rejected[1]), strict=True
        ):
            if not rejected:
                break
            upper = candidate
        return lower, upper
