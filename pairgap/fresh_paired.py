"""Fresh-seed paired evidence and packet receipt for a fixed action universe.

Each edge is selected before an independent seed draw and both scalar outcomes.
The caller owns the fixed continuation distribution and its independent draws.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from decimal import ROUND_CEILING, Decimal, localcontext
from fractions import Fraction
from math import isfinite
from numbers import Integral

from .decision_graph import DecisionGraph, RegretCertificate
from .planned_betting import PlannedBetting


@dataclass(frozen=True)
class RolloutOutcome:
    """A complete physical score or an explicit failure, with actual elapsed time."""

    cost: Fraction | None
    status: str = "completed"
    seconds: float = 0.0

    def __post_init__(self):
        if not self.status or (self.status == "completed") != (self.cost is not None):
            raise ValueError("Completed outcomes require a score; failures require an absent score")
        if not isfinite(self.seconds) or self.seconds < 0:
            raise ValueError("Elapsed seconds must be finite and nonnegative")
        if self.cost is not None:
            object.__setattr__(self, "cost", Fraction(self.cost))


@dataclass(frozen=True)
class FreshPair:
    source: int
    target: int
    draw_index: int
    seed: int
    source_outcome: RolloutOutcome
    target_outcome: RolloutOutcome


@dataclass(frozen=True)
class EdgeEvidence:
    source: int
    target: int
    pairs: int
    mean_difference: Fraction | None
    source_variance: Fraction | None
    target_variance: Fraction | None
    covariance: Fraction | None
    difference_variance: Fraction | None
    lower: Fraction
    upper: Fraction


@dataclass(frozen=True)
class FreshPairedResult:
    """Attempted pairs, validated receipts, actual bytes and declared budgets.

    Observation failures, receipt-size violations and empty evidence intersections
    suppress the certificate. The operation history retains actual receipt bytes.
    Every returned certificate is conditional on the simultaneous valid event.
    """

    observations: tuple[FreshPair, ...]
    edges: tuple[EdgeEvidence, ...]
    certificate: RegretCertificate | None
    stop_reason: str
    physical_query_budget: int
    packet_plan: tuple[str, ...]
    received_bytes: int
    packet_byte_budget: int
    operation_plan: tuple[tuple[str, int | str, int], ...]

    @property
    def recommended_arm(self) -> int | None:
        return self.certificate.action if self.certificate is not None else None

    @property
    def attempted_trajectories(self) -> int:
        return 2 * len(self.observations)

    @property
    def completed_trajectories(self) -> int:
        return sum(
            outcome.status == "completed"
            for pair in self.observations
            for outcome in (pair.source_outcome, pair.target_outcome)
        )


def _upper_transcendental(value: Fraction, operation: str) -> Fraction:
    # Monotone input rounding and one successor enclose the correctly rounded result.
    with localcontext() as context:
        context.prec = 50
        context.rounding = ROUND_CEILING
        argument = Decimal(value.numerator) / Decimal(value.denominator)
        result = argument.ln() if operation == "log" else argument.sqrt()
        return Fraction(result.next_plus())


def empirical_bernstein_radius(
    n: int, variance: Fraction, *, cost_upper: Fraction, edge_count: int, delta: Fraction
) -> Fraction:
    """Outward-rounded radius for both directions and every edge sample count n >= 2."""
    variance, cap, error = map(Fraction, (variance, cost_upper, delta))
    if (
        any(isinstance(x, bool) or not isinstance(x, Integral) for x in (n, edge_count))
        or n < 2
        or edge_count < 1
        or variance < 0
        or cap <= 0
        or not 0 < error < 1
    ):
        raise ValueError("Require n >= 2, positive edge count and cap, and error in (0,1)")
    h = _upper_transcendental(Fraction(4 * edge_count * n * (n - 1)) / error, "log")
    stochastic = _upper_transcendental(2 * variance * h / n, "sqrt") if variance else 0
    return stochastic + 14 * cap * h / (3 * (n - 1))


def collect_fresh_pairs(
    sample_cost: Callable[[int, int], RolloutOutcome],
    draw_seed: Callable[[int], int],
    *,
    pairs: Sequence[tuple[int, int]],
    charges: Sequence[Fraction],
    cost_upper: Fraction,
    delta: Fraction,
    physical_query_budget: int,
    allocation: str = "balanced",
    epsilon: Fraction | None = None,
    packet_requirements: Sequence[Sequence[str]] | None = None,
    packet_sizes: Mapping[str, int] | None = None,
    packet_byte_budget: int = 0,
    receive_packet: Callable[[str], int] | None = None,
    interval_method: str = "empirical_bernstein",
    betting_grid: Sequence[Fraction] | None = None,
    pair_schedule: Sequence[tuple[int, int]] | None = None,
) -> FreshPairedResult:
    """Acquire complete pairs with balanced, witness-path or recorded allocation.

    The fixed action universe retains every pending challenger. Packet receipt
    grows the legal recommendation set. Each action requires every listed packet;
    an empty requirement denotes an initially executable action. The receiver
    validates packet identity and content and returns the actual declared bytes.
    Shared packet identities are received once. Charges retain their fixed values.
    An edge and its required receipts are fixed before draw_seed(draw_index);
    this callback supplies an independent seed from the predeclared continuation
    distribution. Both arms execute afresh with that seed. Repeated random seed
    values represent repeated independent draws.
    There is no outcome cache or one-sided completion path in this interface.

    The budget reserves both trajectories and pending bytes before receipt and
    a draw. An affordable packet bundle enabling an immediate epsilon certificate
    precedes evidence acquisition. Typed failures preserve both outcomes, halt
    acquisition and suppress certification. Unexpected callback
    exceptions propagate. The caller's physical adapter owns durable raw outcomes.
    Balanced allocation round-robins affordable edges. Witness allocation prioritizes
    current worst-path edges, then closed width, pair count and endpoint identity.
    epsilon=None spends the whole budget without stopping. Planned betting uses
    a predeclared normalized mean grid and maximum per-edge sample count equal to
    physical_query_budget divided by two. Recorded allocation consumes pair_schedule
    and retains the original window through early schedule completion. Its input
    transcript owns the predictable sampling identities. Each edge direction receives
    delta divided by twice the fixed edge count. Empirical-Bernstein intervals are
    the default.
    """
    fees = tuple(map(Fraction, charges))
    cap, error = Fraction(cost_upper), Fraction(delta)
    endpoints = tuple(tuple(pair) for pair in pairs)
    tolerance = None if epsilon is None else Fraction(epsilon)
    schedule = None if pair_schedule is None else tuple(tuple(pair) for pair in pair_schedule)
    if (
        not fees
        or any(fee < 0 for fee in fees)
        or cap <= 0
        or not 0 < error < 1
        or isinstance(physical_query_budget, bool)
        or not isinstance(physical_query_budget, Integral)
        or physical_query_budget < 0
        or isinstance(packet_byte_budget, bool)
        or not isinstance(packet_byte_budget, Integral)
        or packet_byte_budget < 0
        or allocation not in ("balanced", "witness", "recorded")
        or ((allocation == "recorded") != (schedule is not None))
        or (schedule is not None and any(pair not in endpoints for pair in schedule))
        or (schedule is not None and 2 * len(schedule) > physical_query_budget)
        or interval_method not in ("empirical_bernstein", "planned_betting")
        or (interval_method == "planned_betting" and betting_grid is None)
        or (interval_method == "empirical_bernstein" and betting_grid is not None)
        or (tolerance is not None and tolerance < 0)
        or not endpoints
        or len(set(endpoints)) != len(endpoints)
        or any(
            len(pair) != 2
            or any(isinstance(a, bool) or not isinstance(a, Integral) for a in pair)
            or not 0 <= pair[0] < pair[1] < len(fees)
            for pair in endpoints
        )
    ):
        raise ValueError("Declare a fixed unique edge universe, valid costs and trajectory budget")
    requirements = (
        tuple(tuple(row) for row in packet_requirements)
        if packet_requirements is not None
        else ((),) * len(fees)
    )
    sizes = dict(packet_sizes or {})
    if (
        len(requirements) != len(fees)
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
        raise ValueError("Declare packet sizes, a receiver and an initially executable action")
    # Sums of x, y, x², y² and xy retain covariance and pair variance exactly.
    moments = {
        pair: [0, Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0)]
        for pair in endpoints
    }
    intervals = dict.fromkeys(endpoints, (-cap, cap))
    betting = (
        {
            pair: PlannedBetting(
                max_pairs=max(1, physical_query_budget // 2),
                alpha=error / (2 * len(endpoints)),
                grid=betting_grid,
            )
            for pair in endpoints
        }
        if interval_method == "planned_betting"
        else {}
    )
    observations = []
    packets = []
    operations = []
    received = set()
    byte_count = 0

    def pending(arms):
        return list(
            dict.fromkeys(
                name for arm in arms for name in requirements[arm] if name not in received
            )
        )

    def affordable(arms):
        return byte_count + sum(sizes[name] for name in pending(arms)) <= packet_byte_budget

    def acquire(arms):
        nonlocal byte_count
        for name in pending(arms):
            actual = receive_packet(name)
            if isinstance(actual, bool) or not isinstance(actual, Integral) or actual < 0:
                raise ValueError("The receiver must return a nonnegative actual byte count")
            byte_count += actual
            operations.append(("packet", name, actual))
            if actual != sizes[name]:
                return False
            received.add(name)
            packets.append(name)
        return True

    def evidence(pair):
        n, sx, sy, sxx, syy, sxy = moments[pair]
        vx = (sxx - sx * sx / n) / (n - 1) if n >= 2 else None
        vy = (syy - sy * sy / n) / (n - 1) if n >= 2 else None
        cov = (sxy - sx * sy / n) / (n - 1) if n >= 2 else None
        return EdgeEvidence(
            *pair,
            n,
            (sy - sx) / n if n else None,
            vx,
            vy,
            cov,
            vx + vy - 2 * cov if n >= 2 else None,
            *intervals[pair],
        )

    def finish(reason, certificate):
        return FreshPairedResult(
            tuple(observations),
            tuple(evidence(p) for p in endpoints),
            certificate,
            reason,
            physical_query_budget,
            tuple(packets),
            byte_count,
            packet_byte_budget,
            tuple(operations),
        )

    graph = DecisionGraph(fees, [fee + cap for fee in fees])
    while True:
        legal = [a for a in range(len(fees)) if not pending([a])]
        certificate = graph.certificate(legal)
        if tolerance is not None and certificate.upper_regret <= tolerance:
            return finish("certified", certificate)
        immediate = [
            a
            for a in range(len(fees))
            if a not in legal
            and affordable([a])
            and tolerance is not None
            and graph.certificate([a]).upper_regret <= tolerance
        ]
        if immediate:
            action = min(immediate, key=lambda a: (sum(sizes[p] for p in pending([a])), a))
            if not acquire([action]):
                return finish("packet_size_mismatch", None)
            continue
        if schedule is not None and len(observations) == len(schedule):
            return finish("schedule_exhausted", certificate)
        if 2 * (len(observations) + 1) > physical_query_budget:
            return finish("budget_exhausted", certificate)
        affordable_pairs = [p for p in endpoints if affordable(p)]
        if not affordable_pairs:
            return finish("packet_budget_exhausted", certificate)
        path = certificate.paths[certificate.challenger]
        path_pairs = {
            tuple(sorted((a - 1, b - 1)))
            for a, b in zip(path, path[1:], strict=False)
            if a > 0 and b > 0
        }
        candidates = [p for p in affordable_pairs if p in path_pairs] or affordable_pairs
        pair = (
            min(affordable_pairs, key=lambda p: (moments[p][0], endpoints.index(p)))
            if allocation == "balanced"
            else min(
                candidates,
                key=lambda p: (
                    -(graph.distance[p[0] + 1][p[1] + 1] + graph.distance[p[1] + 1][p[0] + 1]),
                    moments[p][0],
                    p,
                ),
            )
        )
        if schedule is not None:
            pair = schedule[len(observations)]
            if pair not in affordable_pairs:
                return finish("packet_budget_exhausted", certificate)
        if not acquire(pair):
            return finish("packet_size_mismatch", None)
        seed = draw_seed(len(observations))
        if isinstance(seed, bool) or not isinstance(seed, Integral):
            raise ValueError("The seed draw requires an integer")
        source, target = pair
        left, right = sample_cost(source, int(seed)), sample_cost(target, int(seed))
        if not isinstance(left, RolloutOutcome) or not isinstance(right, RolloutOutcome):
            raise TypeError("The physical adapter must return typed rollout outcomes")
        observations.append(FreshPair(source, target, len(observations), int(seed), left, right))
        operations.extend((("query", source, int(seed)), ("query", target, int(seed))))
        if left.status != "completed" or right.status != "completed":
            return finish("observation_failed", None)
        if not 0 <= left.cost <= cap or not 0 <= right.cost <= cap:
            return finish("support_violation", None)
        n, sx, sy, sxx, syy, sxy = moments[pair]
        x, y = left.cost, right.cost
        moments[pair] = [n + 1, sx + x, sy + y, sxx + x * x, syy + y * y, sxy + x * y]
        edge = evidence(pair)
        if betting:
            normalized_low, normalized_high = betting[pair].update((y - x + cap) / (2 * cap))
            low = max(edge.lower, 2 * cap * normalized_low - cap)
            high = min(edge.upper, 2 * cap * normalized_high - cap)
        else:
            if edge.pairs < 2:
                continue
            radius = empirical_bernstein_radius(
                edge.pairs,
                edge.difference_variance,
                cost_upper=cap,
                edge_count=len(endpoints),
                delta=error,
            )
            low = max(edge.lower, edge.mean_difference - radius)
            high = min(edge.upper, edge.mean_difference + radius)
        if low > high:
            return finish("inconsistent_evidence", None)
        intervals[pair] = low, high
        shift = fees[target] - fees[source]
        try:
            graph.constrain(source, target, high + shift)
            graph.constrain(target, source, -low - shift)
        except ValueError:
            return finish("inconsistent_evidence", None)
