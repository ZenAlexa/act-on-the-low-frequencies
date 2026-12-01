"""Fresh stochastic single-arm sampling-rule adaptations with actual packet costs.

Every requested arm is fixed before its independent seed draw. The six existing
selection rules share bounded stochastic mean intervals and complete observations.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from numbers import Integral
from time import perf_counter

import baseline_allocation
from baseline_allocation import AllocationResult, PairedCosts
from pairgap import DecisionGraph, RegretCertificate, RolloutOutcome
from pairgap.fresh_paired import _upper_transcendental


@dataclass(frozen=True)
class FreshObservation:
    arm: int
    draw_index: int
    seed: int
    outcome: RolloutOutcome


@dataclass(frozen=True)
class FreshBaselineResult:
    method: str
    allocation: AllocationResult | None
    observations: tuple[FreshObservation, ...]
    certificate: RegretCertificate | None
    stop_reason: str
    physical_query_budget: int
    packet_plan: tuple[str, ...]
    received_bytes: int
    packet_byte_budget: int
    operation_plan: tuple[tuple[str, int | str, int], ...]
    elapsed_seconds: float
    receiver_seconds: float
    sampling_callback_seconds: float
    paired_partners: tuple[int, ...] | None = None

    @property
    def recommended_arm(self) -> int | None:
        return self.allocation.recommended_arm if self.allocation is not None else None

    @property
    def attempted_trajectories(self) -> int:
        return len(self.observations)

    @property
    def seed_draws(self) -> int:
        return len({item.draw_index for item in self.observations})

    @property
    def completed_trajectories(self) -> int:
        return sum(item.outcome.status == "completed" for item in self.observations)

    @property
    def rollout_seconds(self) -> float:
        return sum(item.outcome.seconds for item in self.observations)

    @property
    def selector_seconds(self) -> float:
        return self.elapsed_seconds - self.receiver_seconds - self.sampling_callback_seconds


def bounded_mean_interval(
    total: Fraction, count: int, *, cap: Fraction, arm_count: int, delta: Fraction
) -> tuple[Fraction, Fraction]:
    """Outward bounded-mean intervals with error spending across arms and counts.

    The caller supplies independent bounded draws with a fixed conditional mean
    per arm. Summing both-tail fixed-time errors over arms and positive counts
    gives the simultaneous error delta. Adaptive arm choice precedes each draw.
    """
    total, cap, delta = map(Fraction, (total, cap, delta))
    if (
        any(isinstance(x, bool) or not isinstance(x, Integral) for x in (count, arm_count))
        or count < 0
        or arm_count < 1
        or cap <= 0
        or not 0 < delta < 1
        or not 0 <= total <= count * cap
    ):
        raise ValueError("Require valid bounded sums, counts, arm count and error probability")
    if count == 0:
        return Fraction(0), cap
    logarithm = _upper_transcendental(Fraction(2 * arm_count * count * (count + 1)) / delta, "log")
    radius = cap * _upper_transcendental(logarithm / (2 * count), "sqrt")
    mean = total / count
    return max(Fraction(0), mean - radius), min(cap, mean + radius)


def collect_fresh_baseline(
    sample_cost: Callable[[int, int], RolloutOutcome],
    draw_seed: Callable[[int], int],
    *,
    method: str,
    charges: Sequence[Fraction],
    cost_upper: Fraction,
    delta: Fraction,
    physical_query_budget: int,
    packet_requirements: Sequence[Sequence[str]] | None = None,
    packet_sizes: Mapping[str, int] | None = None,
    packet_byte_budget: int = 0,
    receive_packet: Callable[[str], int] | None = None,
    method_options: Mapping | None = None,
    paired_partners: Sequence[int] | None = None,
) -> FreshBaselineResult:
    """Run a fixed-budget rule on new draws from the continuation distribution.

    Methods are varde, sequential_halving, ugape, lucb, grad and
    successive_elimination. Each rule retains its warm start, recommendation
    and selection equations. Every request executes one complete physical
    trajectory. Repeated seed values execute afresh. A LUCB round fixes its two
    identities before two independent draws. The common bounded mean event
    guides UGapE, LUCB and elimination and supplies a final rectangle certificate.
    The certificate covers the full target universe and its own recommended arm.

    All six rules initialize every target arm. The complete packet union must
    fit the byte budget before any query. Receipt occurs at the first request
    for each arm and each shared packet is received once. The receiver validates
    identity and contents and returns actual bytes. Size mismatches and typed
    physical failures retain actual costs and suppress the recommendation.
    Unexpected callback exceptions propagate. Physical score support is [0,C].
    Terminal task failures with defined scores remain completed observations.

    Method options contain existing sampling-rule hyperparameters. The adapter
    uses horizon-sized per-arm request caps; the total budget owns stopping.
    Stochastic mean bounds depend on observed samples and the simultaneous event.
    No finite-population completion bound enters fresh allocation or evaluation.
    Native stopping guarantees and Gaussian-model reproduction remain separate
    implementation work. Wall time includes validation, draws and callbacks;
    reported rollout durations and measured callback durations remain distinct.

    paired_partners activates matched-paired-feedback sampling-rule adaptation.
    Its fixed mapping selects a distinct companion for each primary request.
    Every compared method receives the same mapping and pairing opportunities.
    Both identities and their packet receipts precede one independent seed draw;
    both trajectories execute, including after a typed failure on the first side.
    Both costs update the sampling rule before its next adaptive primary choice.
    Each pair shares draw_index and seed and consumes two physical budget units.
    A LUCB round reserves up to four trajectories across two paired requests.
    Initialization reaches every arm's warm-start count through complete pairs.

    Within-pair outcomes may be dependent. Each arm's fresh sequence requires
    bounded outcomes with the same conditional mean under every allowed partner,
    and a fresh independent seed after the pair has been fixed. The arm-wise
    union event permits cross-arm dependence. The certificate uses marginal
    bounds. Native stopping and paired-difference certificates have separate
    implementation scope. Pair mapping selection belongs to a fixed protocol.
    """
    start = perf_counter()
    methods = {
        name: getattr(baseline_allocation, "allocate_" + name)
        for name in (
            "varde",
            "sequential_halving",
            "ugape",
            "lucb",
            "grad",
            "successive_elimination",
        )
    }
    fees = tuple(map(Fraction, charges))
    cap, error = Fraction(cost_upper), Fraction(delta)
    if (
        method not in methods
        or not fees
        or any(fee < 0 for fee in fees)
        or cap <= 0
        or not 0 < error < 1
        or any(
            isinstance(x, bool) or not isinstance(x, Integral) or x < 0
            for x in (physical_query_budget, packet_byte_budget)
        )
    ):
        raise ValueError("Declare a supported method, nonnegative charges and valid budgets")
    k = len(fees)
    partners = tuple(paired_partners) if paired_partners is not None else None
    requirements = (
        tuple(tuple(row) for row in packet_requirements)
        if packet_requirements is not None
        else ((),) * k
    )
    sizes = dict(packet_sizes or {})
    if (
        len(requirements) != k
        or all(requirements)
        or any(not isinstance(name, str) or not name for row in requirements for name in row)
        or any(len(set(row)) != len(row) for row in requirements)
        or any(name not in sizes for row in requirements for name in row)
        or any(
            isinstance(size, bool) or not isinstance(size, Integral) or size < 0
            for size in sizes.values()
        )
        or (any(requirements) and receive_packet is None)
    ):
        raise ValueError("Declare valid packet sizes, a receiver and an initially executable arm")
    required_bytes = sum(sizes[p] for p in {p for row in requirements for p in row})
    options = dict(method_options or {})
    if set(options) & {
        "sample_cost",
        "population_sizes",
        "charges",
        "budget",
        "lower",
        "upper",
        "mean_bounds",
        "paired_partners",
    }:
        raise ValueError("Method options contain sampling-rule hyperparameters")
    observations, packets, operations = [], [], []
    received = set()
    byte_count = 0
    receiver_seconds = sampling_seconds = 0.0
    totals = [Fraction(0)] * k
    counts = [0] * k

    class AcquisitionHalt(Exception):
        pass

    def sample(arm, index):
        nonlocal byte_count, receiver_seconds, sampling_seconds
        if required_bytes > packet_byte_budget:
            raise AcquisitionHalt("packet_budget_exhausted")
        pair = (arm,) if partners is None else (arm, partners[arm])
        for requested_arm in pair:
            for name in requirements[requested_arm]:
                if name in received:
                    continue
                before = perf_counter()
                actual = receive_packet(name)
                receiver_seconds += perf_counter() - before
                if isinstance(actual, bool) or not isinstance(actual, Integral) or actual < 0:
                    raise ValueError("The receiver must return a nonnegative actual byte count")
                byte_count += actual
                operations.append(("packet", name, actual))
                if actual != sizes[name]:
                    raise AcquisitionHalt("packet_size_mismatch")
                received.add(name)
                packets.append(name)
        draw_index = len(observations) // len(pair)
        seed = draw_seed(draw_index)
        if isinstance(seed, bool) or not isinstance(seed, Integral):
            raise ValueError("The seed draw requires an integer")
        outcomes = []
        for requested_arm in pair:
            before = perf_counter()
            outcome = sample_cost(requested_arm, int(seed))
            sampling_seconds += perf_counter() - before
            if not isinstance(outcome, RolloutOutcome):
                raise TypeError("The physical adapter must return typed rollout outcomes")
            observations.append(FreshObservation(requested_arm, draw_index, int(seed), outcome))
            operations.append(("query", requested_arm, int(seed)))
            outcomes.append(outcome)
        if any(outcome.status != "completed" for outcome in outcomes):
            raise AcquisitionHalt("observation_failed")
        if any(not 0 <= outcome.cost <= cap for outcome in outcomes):
            raise AcquisitionHalt("support_violation")
        for requested_arm, outcome in zip(pair, outcomes, strict=True):
            totals[requested_arm] += outcome.cost
            counts[requested_arm] += 1
        costs = tuple(float(outcome.cost) for outcome in outcomes)
        return costs[0] if partners is None else PairedCosts(*costs)

    def intervals():
        return tuple(
            bounded_mean_interval(total, count, cap=cap, arm_count=k, delta=error)
            for total, count in zip(totals, counts, strict=True)
        )

    if method in ("ugape", "lucb", "successive_elimination"):
        options.update(
            lower=[0] * k,
            upper=[float(cap)] * k,
            mean_bounds=lambda _counts, _means: tuple(zip(*intervals(), strict=True)),
        )
    allocation, certificate = None, None
    try:
        allocation = methods[method](
            sample,
            population_sizes=[physical_query_budget] * k,
            charges=fees,
            budget=physical_query_budget,
            paired_partners=partners,
            **options,
        )
        bounds = intervals()
        graph = DecisionGraph(
            [lo + fee for (lo, _), fee in zip(bounds, fees, strict=True)],
            [hi + fee for (_, hi), fee in zip(bounds, fees, strict=True)],
        )
        certificate = graph.certificate([allocation.recommended_arm])
        reason = allocation.stop_reason
    except AcquisitionHalt as failure:
        reason = str(failure)
    return FreshBaselineResult(
        method,
        allocation,
        tuple(observations),
        certificate,
        reason,
        physical_query_budget,
        tuple(packets),
        byte_count,
        packet_byte_budget,
        tuple(operations),
        perf_counter() - start,
        receiver_seconds,
        sampling_seconds,
        partners,
    )
