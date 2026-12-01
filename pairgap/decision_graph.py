"""The PairGap graph: difference bounds between options and the exact worst-case regret they allow.

Vertex 0 is the reference vertex z and vertex i + 1 is option i. An edge b -> a of weight w records
mu_a - mu_b <= w; shortest paths give the tightest such bound, and the worst-case regret of an option
is the largest distance into it (Eq. 7 and Theorem 5 of the paper), computed in exact rationals.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class RegretCertificate:
    """The executed option, its worst-case regret R_w, the source b that attains it and every shortest path into it."""

    action: int
    upper_regret: Fraction
    challenger: int
    paths: tuple[tuple[int, ...], ...]


class DecisionGraph:
    """Options with rate bounds lower <= mu <= upper, i.e. edges a -> z and z -> a; ``constrain`` adds b -> a."""

    def __init__(self, lower: Sequence[Fraction], upper: Sequence[Fraction]):
        if len(lower) == 0 or len(lower) != len(upper):
            raise ValueError("Provide equal nonempty action-bound vectors")
        self.lower = tuple(map(Fraction, lower))
        self.upper = tuple(map(Fraction, upper))
        if any(lo > hi for lo, hi in zip(self.lower, self.upper, strict=True)):
            raise ValueError("Each lower bound must lie below its upper bound")
        self.size = len(lower) + 1
        self.edges: dict[tuple[int, int], Fraction] = {}
        for a, (lo, hi) in enumerate(zip(self.lower, self.upper, strict=True), 1):
            self.edges[0, a] = hi
            self.edges[a, 0] = -lo
        self.distance: list[list[Fraction]] = []
        self.paths: list[list[tuple[int, ...]]] = []
        self._close()

    def constrain(self, source: int, target: int, upper_difference: Fraction) -> None:
        """Add one declared valid difference bound using zero-based action indices."""
        if not 0 <= source < self.size - 1 or not 0 <= target < self.size - 1:
            raise ValueError("Action index leaves the candidate universe")
        edge = source + 1, target + 1
        bound = Fraction(upper_difference)
        old = self.edges.get(edge)
        self.edges[edge] = min(old, bound) if old is not None else bound
        try:
            self._close()
        except ValueError:
            if old is None:
                del self.edges[edge]
            else:
                self.edges[edge] = old
            self._close()
            raise

    def _close(self) -> None:
        n = self.size
        d = [[Fraction(0) for _ in range(n)] for _ in range(n)]
        paths = [[(b,) if b == a else (b, 0, a) for a in range(n)] for b in range(n)]
        for b in range(n):
            for a in range(n):
                if b == a:
                    continue
                d[b][a] = self.edges.get((b, 0), 0) + self.edges.get((0, a), 0)
                paths[b][a] = tuple(dict.fromkeys((b, 0, a)))
        for (b, a), bound in self.edges.items():
            if bound <= d[b][a]:
                d[b][a], paths[b][a] = bound, (b, a)
        for k in range(n):
            for b in range(n):
                for a in range(n):
                    candidate = d[b][k] + d[k][a]
                    if candidate < d[b][a]:
                        d[b][a] = candidate
                        paths[b][a] = paths[b][k] + paths[k][a][1:]
        if any(d[a][a] < 0 for a in range(n)):
            raise ValueError("Difference bounds have an infeasible negative cycle")
        self.distance, self.paths = d, paths

    def certificate(self, executable: Sequence[int] | None = None) -> RegretCertificate:
        """Minimize worst feasible regret over currently executable choices."""
        legal = list(range(self.size - 1)) if executable is None else list(executable)
        if not legal or any(a < 0 or a >= self.size - 1 for a in legal):
            raise ValueError("Provide a nonempty set of valid executable actions")
        a = min(legal, key=lambda a: (max(row[a + 1] for row in self.distance[1:]), a))
        b = max(range(1, self.size), key=lambda b: self.distance[b][a + 1])
        return RegretCertificate(
            action=a,
            upper_regret=self.distance[b][a + 1],
            challenger=b - 1,
            paths=tuple(self.paths[r][a + 1] for r in range(1, self.size)),
        )

    def extremal_costs(self, challenger: int) -> tuple[Fraction, ...]:
        """Return a feasible completion attaining every gap from this challenger."""
        if not 0 <= challenger < self.size - 1:
            raise ValueError("Challenger leaves the candidate universe")
        potential = self.distance[challenger + 1]
        return tuple(potential[a] - potential[0] for a in range(1, self.size))

    def verify(self) -> None:
        """Check the walk and closed-potential hypotheses of the regret theorem."""
        for b in range(self.size):
            if self.distance[b][b] != 0:
                raise ValueError("Closed distances require a zero diagonal")
            for a in range(self.size):
                path = self.paths[b][a]
                total = sum(
                    (self.edges[x, y] for x, y in zip(path, path[1:], strict=False)),
                    Fraction(0),
                )
                if path[0] != b or path[-1] != a or total != self.distance[b][a]:
                    raise ValueError("A path fails to realize its distance")
                if (b, a) in self.edges and self.distance[b][a] > self.edges[b, a]:
                    raise ValueError("Closure exceeds a direct constraint")
                for c in range(self.size):
                    if self.distance[b][c] > self.distance[b][a] + self.distance[a][c]:
                        raise ValueError("Closure violates the triangle inequality")
