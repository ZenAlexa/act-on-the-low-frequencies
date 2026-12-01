#!/usr/bin/env python3
"""Count paired LIBERO-10 single-decision outcomes per restored state and retained-row depth."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

SHARDS_PER_STATE = 8


def complete_state_records(directory: Path) -> dict[tuple[int, int], list[dict]]:
    sample_starts = collections.defaultdict(set)
    records = collections.defaultdict(list)
    for path in sorted(directory.glob("*.json")):
        shard = json.loads(path.read_text())
        for root in shard["results"]["root_records"]:
            key = (root["task_id"], root["initial_state_index"])
            sample_starts[key].add(shard["protocol"]["sample_start"])
            records[key].append(root)
    return {
        key: records[key]
        for key in sorted(records)
        if len(sample_starts[key]) == SHARDS_PER_STATE
    }


def panel_counts(directory: Path) -> dict:
    states = []
    totals = collections.Counter()
    for (task_id, initial_state_index), roots in complete_state_records(directory).items():
        state = collections.Counter()
        for root in roots:
            for candidate in root["candidates"]:
                for level in ("prefix", "full"):
                    rows = candidate[level]["frequencies_paid"]
                    for sample in candidate[level]["population"]:
                        state[f"rows_{rows}_rollouts"] += 1
                        state[f"rows_{rows}_failures"] += not sample["success"]
        totals.update(state)
        states.append(
            {"task_id": task_id, "initial_state_index": initial_state_index, **dict(sorted(state.items()))}
        )
    return {
        "schema": "libero10-single-decision-panel-counts-v1",
        "complete_states": len(states),
        "tasks": len({state["task_id"] for state in states}),
        "totals": dict(sorted(totals.items())),
        "states": states,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(panel_counts(args.shards), indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
