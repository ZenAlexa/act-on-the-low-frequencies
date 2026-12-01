#!/usr/bin/env python3
"""Compare same-seed success discordance and state-level gaps across option relation classes."""

from __future__ import annotations

import argparse
import itertools
import json
import statistics
from pathlib import Path

from replay_held_out_selection import OPTION_COUNT, load_outcome_matrix

RELATION_CLASSES = ("depth", "candidate", "cross")
GAP_QUANTILES = (0.5, 0.9, 0.95)


def relation(first: int, second: int) -> str:
    same_candidate = first // 2 == second // 2
    same_level = first % 2 == second % 2
    if same_candidate:
        return "depth"
    return "candidate" if same_level else "cross"


def quantile(values: list[float], level: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(level * len(ordered)))]


def panel_summary(states: dict) -> dict:
    discordance = {name: [] for name in RELATION_CLASSES}
    gaps = {name: [] for name in RELATION_CLASSES}
    saturated = 0
    for record in states.values():
        success = record["success"]
        seeds = min(len(success[option]) for option in range(OPTION_COUNT))
        rates = [statistics.fmean(success[option][:seeds]) for option in range(OPTION_COUNT)]
        saturated += max(rates) == 1.0
        for first, second in itertools.combinations(range(OPTION_COUNT), 2):
            name = relation(first, second)
            flips = sum(success[first][j] != success[second][j] for j in range(seeds))
            discordance[name].append(flips / seeds)
            gaps[name].append(abs(rates[first] - rates[second]))
    return {
        "state_count": len(states),
        "saturated_state_count": saturated,
        "relations": {
            name: {
                "pairs": len(discordance[name]),
                "mean_discordance": statistics.fmean(discordance[name]),
                "share_pairs_with_flip": sum(value > 0 for value in discordance[name])
                / len(discordance[name]),
                "gap_quantiles": {
                    str(level): quantile(gaps[name], level) for level in GAP_QUANTILES
                },
            }
            for name in RELATION_CLASSES
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", nargs="+", action="append", metavar="NAME PATH", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {"schema": "relation-discordance-v1", "panels": {}}
    for name, *patterns in args.panel:
        paths = sorted({path for pattern in patterns for path in Path().glob(pattern)})
        result["panels"][name] = {"files": len(paths)} | panel_summary(load_outcome_matrix(paths))
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
