"""Finite-population fixed-budget sampling-rule adaptations of published baselines.

Each rule implements the equations of its published algorithm.
Each node is an executable candidate-depth arm with a known additive charge.
Returned recommendations carry empirical values and query accounting.

paired_partners supplies a protocol-fixed companion for each requested arm.
PairedCosts supplies both realized scalars from that request. Both observations
update counts, empirical means and variances before the next adaptive choice.
Initialization reaches each arm's warm-start count through complete pairs.
Budgets and phase thresholds count trajectories. LUCB rounds reserve two paired
requests, consuming up to four trajectories. Pair feedback extends the sampling rules.
A fixed companion remains observable after its removal from the primary active
set. Each new scalar contributes to that arm's empirical statistics and costs.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from numbers import Integral

import numpy as np


@dataclass(frozen=True)
class AllocationResult:
    """A recommendation and the exact chronological oracle requests it consumed."""

    recommended_arm: int
    sample_plan: tuple[tuple[int, int], ...]
    query_counts: tuple[int, ...]
    empirical_charged_means: tuple[float, ...]
    stop_reason: str


@dataclass(frozen=True)
class PairedCosts:
    """Two scalar costs from one declared pair, ordered primary then partner."""

    primary: float
    partner: float


class _Samples:
    def __init__(
        self, sample_cost, population_sizes, charges, budget, warm_start, paired_partners=None
    ):
        self.sizes = tuple(population_sizes)
        self.charges = np.asarray(charges, dtype=float)
        integers = (*self.sizes, budget, warm_start)
        if any(isinstance(n, bool) or not isinstance(n, Integral) for n in integers):
            raise ValueError("population sizes, budget and warm start require integers")
        k = len(self.sizes)
        if (
            k == 0
            or warm_start < 1
            or any(n < warm_start for n in self.sizes)
            or budget < k * warm_start
            or budget > sum(self.sizes)
            or self.charges.shape != (k,)
            or not np.all(np.isfinite(self.charges))
            or np.any(self.charges < 0)
        ):
            raise ValueError("complete warm start and finite nonnegative charges are required")
        self.partners = tuple(paired_partners) if paired_partners is not None else None
        if self.partners is not None and (
            len(self.partners) != k
            or any(
                isinstance(a, bool) or not isinstance(a, Integral) or a < 0 or a >= k or a == i
                for i, a in enumerate(self.partners)
            )
        ):
            raise ValueError("paired partners require one distinct valid arm per primary arm")
        self.batch_size = 2 if self.partners is not None else 1
        self.budget = budget
        initialization = [0] * k
        initial_plan = []
        for level in range(1, warm_start + 1):
            for arm in range(k):
                if initialization[arm] < level:
                    initial_plan.append(arm)
                    initialization[arm] += 1
                    if self.partners is not None:
                        initialization[self.partners[arm]] += 1
        if sum(initialization) > budget or any(
            n > size for n, size in zip(initialization, self.sizes, strict=True)
        ):
            raise ValueError("complete paired warm start must fit population caps and budget")
        self.sample_cost = sample_cost
        self.counts = np.zeros(k, dtype=np.int64)
        self.means = np.zeros(k)
        self.m2 = np.zeros(k)
        self.plan: list[tuple[int, int]] = []
        for arm in initial_plan:
            self.pull(arm)

    @property
    def budget_exhausted(self):
        return len(self.plan) + self.batch_size > self.budget

    def pull(self, arm: int) -> None:
        value = self.sample_cost(arm, int(self.counts[arm]))
        if self.partners is None:
            self.observe(arm, float(value))
        else:
            if not isinstance(value, PairedCosts):
                raise TypeError("paired requests require typed primary and partner costs")
            self.observe(arm, float(value.primary))
            self.observe(self.partners[arm], float(value.partner))

    def observe(self, arm: int, value: float) -> None:
        index = int(self.counts[arm])
        if not math.isfinite(value) or not math.isfinite(value + self.charges[arm]):
            raise ValueError("the queried cost and charged cost require finite values")
        self.plan.append((arm, index))
        self.counts[arm] += 1
        delta = value - self.means[arm]
        self.means[arm] += delta / self.counts[arm]
        self.m2[arm] += delta * (value - self.means[arm])
        if not math.isfinite(self.means[arm]) or not math.isfinite(self.m2[arm]):
            raise ValueError("queried costs exceed the floating-point accumulation range")

    def available(self, arms: Sequence[int]) -> list[int]:
        return [
            a
            for a in arms
            if self.counts[a] < self.sizes[a]
            and (
                self.partners is None
                or self.counts[self.partners[a]] < self.sizes[self.partners[a]]
            )
        ]

    def result(self, arm: int, reason: str) -> AllocationResult:
        return AllocationResult(
            int(arm),
            tuple(self.plan),
            tuple(map(int, self.counts)),
            tuple(map(float, self.means + self.charges)),
            reason,
        )


def allocate_varde(
    sample_cost: Callable[[int, int], float | PairedCosts],
    *,
    population_sizes: Sequence[int],
    charges: Sequence[float],
    budget: int,
    paired_partners: Sequence[int] | None = None,
    warm_start: int = 2,
    temperature: float = 0.1,
    variance_floor: float = 0.01,
) -> AllocationResult:
    """Minimize charged cost using VarDE-LSE query allocation.

    The callback reveals one physical cost at the requested arm-local index.
    Warm-start requests count toward the budget. Reward is negative charged cost.
    Allocation scores are squared softmax weights times sample variance divided
    by n(n+1). An arm with one observation has infinite initial variance.
    Exhausted arms leave the query pool; all arms retain recommendation eligibility.
    Ties use increasing arm index. This is a fixed-budget finite-population rule.
    """
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature requires a finite positive value")
    if not math.isfinite(variance_floor) or variance_floor < 0:
        raise ValueError("variance floor requires a finite nonnegative value")
    samples = _Samples(sample_cost, population_sizes, charges, budget, warm_start, paired_partners)
    arms = list(range(len(samples.sizes)))
    while not samples.budget_exhausted:
        available = samples.available(arms)
        if not available:
            return samples.result(
                int(np.argmin(samples.means + samples.charges)), "active_population_exhausted"
            )
        values = samples.means + samples.charges
        # The shared softmax normalizer cancels when ranking allocation scores.
        log_scores = []
        for arm in available:
            n = int(samples.counts[arm])
            if n == 1:
                log_scores.append(math.inf)
                continue
            variance = max(samples.m2[arm] / (n - 1), variance_floor)
            log_scores.append(
                -2 * ((values[arm] - min(values)) / temperature)
                + (math.log(variance) if variance > 0 else -math.inf)
                - math.log(n)
                - math.log(n + 1)
            )
        samples.pull(available[int(np.argmax(log_scores))])
    best = int(np.argmin(samples.means + samples.charges))
    return samples.result(best, "budget_exhausted")


def allocate_sequential_halving(
    sample_cost: Callable[[int, int], float | PairedCosts],
    *,
    population_sizes: Sequence[int],
    charges: Sequence[float],
    budget: int,
    paired_partners: Sequence[int] | None = None,
    warm_start: int = 1,
) -> AllocationResult:
    """Use charged phase means and the published VarDE SH comparison schedule.

    Each phase balances active-arm counts and retains its cheapest upper half.
    The per-arm phase threshold is floor(budget / (active_count * ceil(log2(K)))).
    The final two arms share the remaining budget. Finite populations cap queries;
    exhaustion of every surviving population returns its actual query count.
    Within cost ties the larger arm index survives; query ties follow survivor order.
    Warm-start requests use increasing arm index and count toward the budget.
    """
    samples = _Samples(sample_cost, population_sizes, charges, budget, warm_start, paired_partners)
    k = len(samples.sizes)
    phases = max(1, (k - 1).bit_length())
    active = list(range(k))
    start_counts = np.zeros(k, dtype=np.int64)
    start_sums = np.zeros(k)

    def phase_mean(arm):
        count = int(samples.counts[arm] - start_counts[arm])
        if count == 0:
            if samples.counts[arm] == samples.sizes[arm]:
                return samples.means[arm] + samples.charges[arm]
            return math.inf
        total = samples.means[arm] * samples.counts[arm] - start_sums[arm]
        return total / count + samples.charges[arm]

    reason = "budget_exhausted"
    while not samples.budget_exhausted:
        phase_counts = samples.counts - start_counts
        threshold = budget // (len(active) * phases)
        if len(active) > 2 and min(phase_counts[active]) >= max(1, threshold):
            ranked = sorted(active, key=lambda a: (-phase_mean(a), a))
            active = ranked[-((len(active) + 1) // 2) :]
            start_counts = samples.counts.copy()
            start_sums = samples.means * samples.counts
        available = samples.available(active)
        if not available:
            reason = "active_population_exhausted"
            break
        arm = min(available, key=lambda a: samples.counts[a] - start_counts[a])
        samples.pull(arm)
    best = min(active, key=phase_mean)
    return samples.result(best, reason)


def _bounded_samples(
    sample_cost, population_sizes, charges, budget, warm_start, lower, upper, paired_partners
):
    lo, hi = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    k = len(population_sizes)
    if (
        lo.shape != (k,)
        or hi.shape != (k,)
        or not np.all(np.isfinite(lo))
        or not np.all(np.isfinite(hi))
        or np.any(lo > hi)
    ):
        raise ValueError("physical supports require ordered finite bounds for every arm")

    def bounded_cost(arm, index):
        value = sample_cost(arm, index)
        observations = (
            ((arm, value.primary), (paired_partners[arm], value.partner))
            if isinstance(value, PairedCosts) and paired_partners is not None
            else ((arm, float(value)),)
        )
        for observed_arm, cost in observations:
            if not lo[observed_arm] <= cost <= hi[observed_arm]:
                raise ValueError("observed physical cost violates its finite declared support")
        return value

    samples = _Samples(bounded_cost, population_sizes, charges, budget, warm_start, paired_partners)
    return samples, lo, hi


def _population_intervals(samples, lower, upper):
    observed = samples.counts / np.asarray(samples.sizes)
    known = observed * samples.means + samples.charges
    remaining = 1 - observed
    return known + remaining * lower, known + remaining * upper


def _allocation_intervals(samples, lower, upper, mean_bounds):
    if mean_bounds is None:
        return _population_intervals(samples, lower, upper)
    bottom, top = (
        np.asarray(endpoint, dtype=float)
        for endpoint in mean_bounds(
            tuple(map(int, samples.counts)), tuple(map(float, samples.means))
        )
    )
    if (
        bottom.shape != samples.means.shape
        or top.shape != samples.means.shape
        or not np.all(np.isfinite(bottom))
        or not np.all(np.isfinite(top))
        or np.any(bottom > top)
        or np.any(bottom < lower)
        or np.any(top > upper)
    ):
        raise ValueError("mean bounds require ordered finite endpoints within physical support")
    return bottom + samples.charges, top + samples.charges


def allocate_ugape(
    sample_cost: Callable[[int, int], float | PairedCosts],
    *,
    population_sizes: Sequence[int],
    charges: Sequence[float],
    budget: int,
    lower: Sequence[float],
    upper: Sequence[float],
    paired_partners: Sequence[int] | None = None,
    warm_start: int = 1,
    mean_bounds: Callable[
        [tuple[int, ...], tuple[float, ...]], tuple[Sequence[float], Sequence[float]]
    ]
    | None = None,
) -> AllocationResult:
    """Apply UGapE's single-best-arm gap rule to finite-population cost bounds.

    Each arm's declared physical support covers every member of its population.
    A queried member contributes its observed cost and each remaining member
    contributes its support endpoints. Known charges translate both endpoints.
    The candidate minimizes U[a] - min(L[b] for b != a). Its challenger minimizes
    L outside the candidate, with wider-interval priority on endpoint ties.
    Query the wider available endpoint arm; remaining ties use increasing index.

    The recommendation retains the smallest candidate gap across all evaluated
    histories, including initialization and the final observation. Equal gaps
    retain the earliest recommendation. Warm-start requests count toward budget.
    Exhaustion of both selected populations returns active_population_exhausted.
    A single arm consumes its declared budget. Float endpoints guide allocation;
    the common exact certificate is evaluated by the caller. This adaptation
    uses finite-population bounds and carries the primary sampling-rule identity.
    mean_bounds optionally supplies physical mean endpoints from the complete
    count and empirical-mean vectors. Its caller owns the sampling model and
    validity event. Known charges translate those endpoints. This callback
    supports fresh stochastic allocation through the same selection rule.
    """
    samples, lo, hi = _bounded_samples(
        sample_cost, population_sizes, charges, budget, warm_start, lower, upper, paired_partners
    )
    arms = list(range(len(samples.sizes)))
    best, best_gap = 0, math.inf
    while True:
        bottom, top = _allocation_intervals(samples, lo, hi, mean_bounds)
        widths = (
            (1 - samples.counts / np.asarray(samples.sizes)) * (hi - lo)
            if mean_bounds is None
            else top - bottom
        )
        gaps = [
            top[a] - min(bottom[b] for b in arms if b != a) if len(arms) > 1 else 0.0 for a in arms
        ]
        candidate = min(arms, key=lambda a: (gaps[a], a))
        if gaps[candidate] < best_gap:
            best, best_gap = candidate, gaps[candidate]
        if samples.budget_exhausted:
            return samples.result(best, "budget_exhausted")
        pair = [candidate]
        if len(arms) > 1:
            challenger = min(
                (a for a in arms if a != candidate),
                key=lambda a: (bottom[a], -widths[a], a),
            )
            pair.append(challenger)
        available = samples.available(pair)
        if not available:
            return samples.result(best, "active_population_exhausted")
        samples.pull(min(available, key=lambda a: (-widths[a], a)))


def allocate_lucb(
    sample_cost: Callable[[int, int], float | PairedCosts],
    *,
    population_sizes: Sequence[int],
    charges: Sequence[float],
    budget: int,
    lower: Sequence[float],
    upper: Sequence[float],
    paired_partners: Sequence[int] | None = None,
    warm_start: int = 1,
    mean_bounds: Callable[
        [tuple[int, ...], tuple[float, ...]], tuple[Sequence[float], Sequence[float]]
    ]
    | None = None,
) -> AllocationResult:
    """Apply LUCB's empirical-incumbent and endpoint-challenger sampling rule.

    Declared physical supports cover the complete finite populations. Remaining
    members contribute their support endpoints; observations contribute actual
    costs. The incumbent minimizes empirical charged cost and the challenger
    minimizes the lower completion endpoint among every other arm.
    All ties use increasing arm index. Each round fixes both identities before
    querying incumbent then challenger, and queries each available identity once.
    Exhausted arms keep their exact values and recommendation eligibility.

    Every warm-start query counts. A round starts when its complete available
    pair fits the remaining budget; an unused final query is reported in the
    exact sample plan. Exhaustion of both selected populations returns
    active_population_exhausted. A single arm consumes its declared budget.
    The return value uses the final empirical minimum. This fixed-budget
    adaptation leaves the exact certificate to the caller.
    mean_bounds optionally supplies physical mean endpoints from the complete
    count and empirical-mean vectors. Its caller owns the sampling model and
    validity event. Known charges translate those endpoints. This callback
    supports fresh stochastic allocation through the same selection rule.
    """
    samples, lo, hi = _bounded_samples(
        sample_cost, population_sizes, charges, budget, warm_start, lower, upper, paired_partners
    )
    arms = list(range(len(samples.sizes)))
    while True:
        incumbent = min(arms, key=lambda a: (samples.means[a] + samples.charges[a], a))
        if samples.budget_exhausted:
            return samples.result(incumbent, "budget_exhausted")
        bottom, _ = _allocation_intervals(samples, lo, hi, mean_bounds)
        pair = [incumbent]
        if len(arms) > 1:
            pair.append(min((a for a in arms if a != incumbent), key=lambda a: (bottom[a], a)))
        available = samples.available(pair)
        if not available:
            return samples.result(incumbent, "active_population_exhausted")
        if len(samples.plan) + samples.batch_size * len(available) > budget:
            return samples.result(incumbent, "budget_exhausted")
        for arm in available:
            if samples.available([arm]):
                samples.pull(arm)


def allocate_successive_elimination(
    sample_cost: Callable[[int, int], float | PairedCosts],
    *,
    population_sizes: Sequence[int],
    charges: Sequence[float],
    budget: int,
    lower: Sequence[float],
    upper: Sequence[float],
    paired_partners: Sequence[int] | None = None,
    warm_start: int = 1,
    mean_bounds: Callable[
        [tuple[int, ...], tuple[float, ...]], tuple[Sequence[float], Sequence[float]]
    ]
    | None = None,
) -> AllocationResult:
    """Round-robin active arms using finite-population endpoint elimination.

    Supports, initialization and sample identities follow allocate_ugape. After
    initialization and each complete round, retain arms with L[a] <= min(U).
    Strict separation preserves exact population ties. Each round queries every
    available active arm once in increasing index order. The budget may truncate
    the final round; its current empirical minimum supplies the recommendation.
    A single surviving arm returns single_survivor with actual query accounting.
    Exhaustion of the surviving populations returns active_population_exhausted.

    This fixed-budget sampling-rule adaptation uses the unknown-bias Successive
    Elimination active-set structure. Finite-population completion endpoints
    determine eliminations; the caller evaluates the common exact certificate.
    mean_bounds optionally supplies physical mean endpoints from the complete
    count and empirical-mean vectors. Its caller owns the sampling model and
    validity event. Known charges translate those endpoints. This callback
    supports fresh stochastic allocation through the same selection rule.
    """
    samples, lo, hi = _bounded_samples(
        sample_cost, population_sizes, charges, budget, warm_start, lower, upper, paired_partners
    )
    active = list(range(len(samples.sizes)))
    while True:
        bottom, top = _allocation_intervals(samples, lo, hi, mean_bounds)
        best_upper = min(top[a] for a in active)
        active = [a for a in active if bottom[a] <= best_upper]
        best = min(active, key=lambda a: (samples.means[a] + samples.charges[a], a))
        if samples.budget_exhausted:
            return samples.result(best, "budget_exhausted")
        if len(active) == 1:
            return samples.result(best, "single_survivor")
        available = samples.available(active)
        if not available:
            return samples.result(best, "active_population_exhausted")
        for arm in available:
            if samples.budget_exhausted:
                best = min(active, key=lambda a: (samples.means[a] + samples.charges[a], a))
                return samples.result(best, "budget_exhausted")
            if samples.available([arm]):
                samples.pull(arm)


def allocate_grad(
    sample_cost: Callable[[int, int], float | PairedCosts],
    *,
    population_sizes: Sequence[int],
    charges: Sequence[float],
    budget: int,
    paired_partners: Sequence[int] | None = None,
    warm_start: int = 1,
    variance_scale: float = 1.0,
    learning_rate: float | None = None,
) -> AllocationResult:
    """Allocate finite-population queries with GRAD's Gaussian-information rule.

    variance_scale is the positive common variance in the Gaussian KL score.
    On bounded physical populations it is a declared allocation hyperparameter.
    Each update finds the least-information empirical challenger and accumulates
    its two-coordinate subgradient. Exponential weights use learning_rate, or
    1/sqrt(update_count + 1). Forced exploration uses 1/(4*sqrt(next_query_count)).
    These clocks follow the MF-GRAD authors' BAIGradientLearner implementation.
    Paired feedback increments target allocation mass by two physical outcomes
    per update. Its companion observations contribute to the tracking counts.
    Initialization, known charges and accounting follow allocate_varde.

    All arms retain optimization and recommendation eligibility. Exhausted arms
    leave the tracking query pool. Every tie uses increasing arm index. The
    empirical charged minimum is returned at budget exhaustion. This interface
    implements a fixed-budget sampling rule.
    """
    if not math.isfinite(variance_scale) or variance_scale <= 0:
        raise ValueError("variance scale requires a finite positive value")
    if learning_rate is not None and (not math.isfinite(learning_rate) or learning_rate <= 0):
        raise ValueError("learning rate requires a finite positive value")
    samples = _Samples(sample_cost, population_sizes, charges, budget, warm_start, paired_partners)
    k = len(samples.sizes)
    arms = list(range(k))
    log_weights = np.full(k, -math.log(k))
    cumulative_gradient = np.zeros(k)
    cumulative_target = np.zeros(k)
    update = 0
    while not samples.budget_exhausted:
        update += 1
        values = samples.means + samples.charges
        incumbent = int(np.argmin(values))
        gradient = np.zeros(k)
        alternatives = []
        for arm in arms:
            if arm == incumbent:
                continue
            pair_log_mass = np.logaddexp(log_weights[incumbent], log_weights[arm])
            incumbent_fraction = math.exp(log_weights[incumbent] - pair_log_mass)
            arm_fraction = math.exp(log_weights[arm] - pair_log_mass)
            gap = float(values[arm] - values[incumbent])
            log_information = (
                log_weights[incumbent]
                + log_weights[arm]
                - pair_log_mass
                + 2 * math.log(gap)
                - math.log(2)
                - math.log(variance_scale)
                if gap > 0
                else -math.inf
            )
            alternatives.append((log_information, arm, incumbent_fraction, arm_fraction, gap))
        if alternatives:
            _, challenger, incumbent_fraction, arm_fraction, gap = min(alternatives)
            standardized_gap = gap / math.sqrt(variance_scale)
            gradient[incumbent] = (arm_fraction * standardized_gap) ** 2 / 2
            gradient[challenger] = (incumbent_fraction * standardized_gap) ** 2 / 2
        cumulative_gradient += gradient
        rate = learning_rate if learning_rate is not None else 1 / math.sqrt(update + 1)
        logits = rate * (cumulative_gradient - max(cumulative_gradient))
        if not np.all(np.isfinite(logits)):
            raise ValueError("GRAD information scores exceed the floating-point range")
        log_weights = logits - math.log(float(np.exp(logits).sum()))
        exploration = 1 / (4 * math.sqrt(len(samples.plan) + 1))
        cumulative_target += samples.batch_size * (
            (1 - exploration) * np.exp(log_weights) + exploration / k
        )
        available = samples.available(arms)
        if not available:
            return samples.result(
                int(np.argmin(samples.means + samples.charges)), "active_population_exhausted"
            )
        arm = max(available, key=lambda a: cumulative_target[a] - samples.counts[a])
        samples.pull(arm)
    return samples.result(int(np.argmin(samples.means + samples.charges)), "budget_exhausted")
