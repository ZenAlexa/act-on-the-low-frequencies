#!/usr/bin/env python3
"""Recompute fresh-sampling certificates with empirical-Bernstein paired intervals."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

COST_CAP = 1.01
TOLERANCE = 0.01
TOTAL_ERROR_BUDGET = 1 / 20
BIDIRECTIONAL_EDGES_PER_STATE = 7
BIT_PRICE = 5e-8
PREFIX_BITS = 560
FULL_BITS = 1328
OPTION_COUNT = 8
SAMPLE_COUNT_LIMIT = 1_000_000


def option_bits(option: int) -> int:
    return PREFIX_BITS if option % 2 == 0 else FULL_BITS


def paired_differences(records: list[dict]) -> dict[tuple[int, int], list[float]]:
    draws: dict[tuple[str, int], dict[int, tuple[int, float]]] = defaultdict(dict)
    for record in records:
        identity = record["identity"]
        key = (identity["method"], identity["draw_index"])
        draws[key][identity["arm_index"]] = (identity["seed"], record["outcome"]["physical_cost"])
    edges: dict[tuple[int, int], list[float]] = defaultdict(list)
    for draw in draws.values():
        if len(draw) != 2:
            raise ValueError("every draw pairs exactly two options")
        source, target = sorted(draw)
        if draw[source][0] != draw[target][0]:
            raise ValueError("paired options share one continuation seed")
        edges[(source, target)].append(draw[target][1] - draw[source][1])
    return edges


def time_uniform_error(edge_error: float, sample_count: int) -> float:
    return edge_error / (sample_count * (sample_count + 1))


def empirical_bernstein_radius(
    variance: float, sample_count: int, support: float, error: float
) -> float:
    if sample_count < 2:
        return math.inf
    logarithm = math.log(2 / error)
    return math.sqrt(2 * variance * logarithm / sample_count) + 7 * support * logarithm / (
        3 * (sample_count - 1)
    )


def pairs_to_tolerance(variance: float, support: float, edge_error: float) -> int:
    low, high = 2, SAMPLE_COUNT_LIMIT
    if (
        empirical_bernstein_radius(variance, high, support, time_uniform_error(edge_error, high))
        > TOLERANCE
    ):
        return SAMPLE_COUNT_LIMIT
    while low < high:
        middle = (low + high) // 2
        radius = empirical_bernstein_radius(
            variance, middle, support, time_uniform_error(edge_error, middle)
        )
        if radius <= TOLERANCE:
            high = middle
        else:
            low = middle + 1
    return low


def regret_bounds(
    edges: dict[tuple[int, int], list[float]], edge_error: float, *, observed_envelope: bool = False
) -> list[float]:
    distance = [
        [0.0 if a == b else math.inf for a in range(OPTION_COUNT)] for b in range(OPTION_COUNT)
    ]
    for (source, target), differences in edges.items():
        count = len(differences)
        mean = statistics.fmean(differences)
        variance = statistics.variance(differences) if count > 1 else 0.0
        support = (
            2 * max(abs(value) for value in differences) if observed_envelope else 2 * COST_CAP
        )
        radius = empirical_bernstein_radius(
            variance, count, support, time_uniform_error(edge_error, count)
        )
        bit_gap = BIT_PRICE * (option_bits(target) - option_bits(source))
        distance[source][target] = min(distance[source][target], mean + bit_gap + radius)
        distance[target][source] = min(distance[target][source], -mean - bit_gap + radius)
    for middle in range(OPTION_COUNT):
        for source in range(OPTION_COUNT):
            for target in range(OPTION_COUNT):
                through = distance[source][middle] + distance[middle][target]
                if through < distance[source][target]:
                    distance[source][target] = through
    return [max(distance[b][a] for b in range(OPTION_COUNT)) for a in range(OPTION_COUNT)]


def analyze(payload: dict) -> dict:
    states = sorted({unit["root_index"] for unit in payload["units"]})
    edge_error = TOTAL_ERROR_BUDGET / (len(states) * BIDIRECTIONAL_EDGES_PER_STATE * 2)
    by_state_method: dict[int, dict[str, list[dict]]] = defaultdict(dict)
    for unit in payload["units"]:
        by_state_method[unit["root_index"]][unit["method"]] = unit["checkpoint_snapshot"]["records"]
    state_rows = []
    for state in states:
        pooled_records = [
            record for records in by_state_method[state].values() for record in records
        ]
        pooled_edges = paired_differences(pooled_records)
        own_edges = paired_differences(by_state_method[state]["dsat_witness"])
        pooled_regret = regret_bounds(pooled_edges, edge_error)
        own_regret = regret_bounds(own_edges, edge_error)
        envelope_regret = regret_bounds(pooled_edges, edge_error, observed_envelope=True)
        edge_rows = []
        for (source, target), differences in sorted(pooled_edges.items()):
            variance = statistics.variance(differences)
            envelope = max(abs(value) for value in differences)
            edge_rows.append(
                {
                    "edge": [source, target],
                    "pair_count": len(differences),
                    "mean_difference": statistics.fmean(differences),
                    "variance": variance,
                    "largest_absolute_difference": envelope,
                    "pairs_to_tolerance_universal_support": pairs_to_tolerance(
                        variance, 2 * COST_CAP, edge_error
                    ),
                    "pairs_to_tolerance_zero_variance": pairs_to_tolerance(
                        0.0, 2 * COST_CAP, edge_error
                    ),
                    "pairs_to_tolerance_observed_envelope": pairs_to_tolerance(
                        variance, 2 * envelope, edge_error
                    )
                    if envelope > 0
                    else 2,
                }
            )
        state_rows.append(
            {
                "root_index": state,
                "pooled_pair_count": sum(len(values) for values in pooled_edges.values()),
                "pooled_smallest_regret_bound": min(pooled_regret),
                "pairgap_smallest_regret_bound": min(own_regret),
                "pooled_certified": min(pooled_regret) <= TOLERANCE,
                "pairgap_certified": min(own_regret) <= TOLERANCE,
                "observed_envelope_certified": min(envelope_regret) <= TOLERANCE,
                "edges": edge_rows,
            }
        )
    edges = [edge for row in state_rows for edge in row["edges"]]
    return {
        "schema": "variance-adaptive-paired-certificate-v1",
        "interval": "empirical-Bernstein, time-uniform over sample count",
        "tolerance": TOLERANCE,
        "cost_cap": COST_CAP,
        "directional_edge_error": edge_error,
        "state_count": len(states),
        "pairgap_certified_states": sum(row["pairgap_certified"] for row in state_rows),
        "pooled_certified_states": sum(row["pooled_certified"] for row in state_rows),
        "pooled_pairs_per_edge_range": [
            min(edge["pair_count"] for edge in edges),
            max(edge["pair_count"] for edge in edges),
        ],
        "smallest_pooled_regret_bound": min(
            row["pooled_smallest_regret_bound"] for row in state_rows
        ),
        "zero_variance_pairs_to_tolerance": edges[0]["pairs_to_tolerance_zero_variance"],
        "universal_support_pairs_to_tolerance_range": [
            min(edge["pairs_to_tolerance_universal_support"] for edge in edges),
            max(edge["pairs_to_tolerance_universal_support"] for edge in edges),
        ],
        "observed_envelope_pairs_to_tolerance_range": [
            min(edge["pairs_to_tolerance_observed_envelope"] for edge in edges),
            max(edge["pairs_to_tolerance_observed_envelope"] for edge in edges),
        ],
        "observed_envelope_certified_states": sum(
            row["observed_envelope_certified"] for row in state_rows
        ),
        "concordant_edge_count": sum(
            edge["largest_absolute_difference"] < TOLERANCE for edge in edges
        ),
        "concordant_edge_pairs_to_tolerance_range": [
            min(
                edge["pairs_to_tolerance_observed_envelope"]
                for edge in edges
                if edge["largest_absolute_difference"] < TOLERANCE
            ),
            max(
                edge["pairs_to_tolerance_observed_envelope"]
                for edge in edges
                if edge["largest_absolute_difference"] < TOLERANCE
            ),
        ],
        "zero_envelope_edge_count": sum(edge["largest_absolute_difference"] == 0 for edge in edges),
        "edge_count": len(edges),
        "states": state_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(json.loads(args.panel.read_text()))
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
