#!/usr/bin/env python3
"""Rank association between the energy that dropped cosine rows carry and the task-level success change of FPE.

For each of the twenty Spatial and Goal tasks, the dropped share at k rows divides the six-axis quantized energy of rows
k+1..8, summed over every call of the 500 quantized-full episodes per suite, by the task total. The success change is the
paired task-level change of the k-row arm against the quantized full code. The script reports Spearman's correlation
with average ranks for ties and a two-sided permutation P value over seeded permutations of the success changes.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results/decision-adaptive-successive-refinement"
GEOMETRY = RESULTS / "openvla-oft-spectral-geometry-v1.json"
OUTCOMES = RESULTS / "openvla-oft-frequency-truncation-v1.json"
SUITES = ("libero_spatial", "libero_goal")
PERMUTATIONS, SEED = 100_000, 7


def ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    result = [0.0] * len(values)
    start = 0
    while start < len(order):
        stop = start
        while stop + 1 < len(order) and values[order[stop + 1]] == values[order[start]]:
            stop += 1
        for index in order[start:stop + 1]:
            result[index] = (start + stop) / 2 + 1
        start = stop + 1
    return result


def pearson(first: list[float], second: list[float]) -> float:
    mean_first, mean_second = sum(first) / len(first), sum(second) / len(second)
    numerator = sum((a - mean_first) * (b - mean_second) for a, b in zip(first, second))
    denominator = (sum((a - mean_first) ** 2 for a in first) * sum((b - mean_second) ** 2 for b in second)) ** .5
    return numerator / denominator


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    geometry = json.loads(GEOMETRY.read_text())
    contrasts = {(row["suite"], row["arm"]): row for row in json.loads(OUTCOMES.read_text())["contrasts"]
                 if row["reference"] == "quantized_full"}
    if geometry["axes"][6] != "gripper" or geometry["horizon"] != 8:
        raise ValueError("the spectral record changed its axes or horizon")
    report = {"schema": "openvla-oft-task-energy-success-v1", "tasks": 2 * 10, "permutations": PERMUTATIONS, "seed": SEED,
              "sources": [GEOMETRY.name, OUTCOMES.name], "by_rows": {}}
    for rows in (2, 4):
        dropped, changes = [], []
        for suite in SUITES:
            row = contrasts[(suite, f"freq_{rows}")]
            for task in range(10):
                energy = geometry["suites"][suite]["tasks"][str(task)]["quantized_energy_by_frequency_axis"]
                total = sum(energy[frequency][axis] for frequency in range(8) for axis in range(6))
                tail = sum(energy[frequency][axis] for frequency in range(rows, 8) for axis in range(6))
                dropped.append(100 * tail / total)
                changes.append(row["task_success_differences_points"][task])
        observed = pearson(ranks(dropped), ranks(changes))
        generator = random.Random(SEED + rows)
        shuffled, extreme = list(changes), 0
        rank_dropped = ranks(dropped)
        for _ in range(PERMUTATIONS):
            generator.shuffle(shuffled)
            extreme += abs(pearson(rank_dropped, ranks(shuffled))) >= abs(observed) - 1e-12
        report["by_rows"][str(rows)] = {
            "spearman": observed, "permutation_p_two_sided": extreme / PERMUTATIONS,
            "dropped_share_percent_range": [min(dropped), max(dropped)],
            "distinct_success_changes_points": sorted({round(change, 6) for change in changes})}
    output.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report["by_rows"], indent=1))


if __name__ == "__main__":
    main()
