#!/usr/bin/env python3
"""Closed-loop success against coefficient bits per call for three codes of a finished chunk.

Reads OpenVLA-OFT shard records, pairs every arm with the quantized full code of its suite and seed
on the states the arm ran, and writes one point per suite, code family and payload under
openvla-oft-rate-success-curves-protocol.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from analyze_openvla_oft_official_scale import (
    NON_INFERIORITY_LEVEL,
    OFFICIAL_SCALE_TASK_COUNT,
    contrast_on_arm_states,
    shard_arm,
)

SCHEMA = "dsat-openvla-oft-rate-success-curves-v1"
SUITE_SEED = {"libero_spatial": 7, "libero_goal": 7, "libero_10": 8}
VALUES_PER_CHUNK = 56  # 8 steps by 7 action dimensions
REFERENCE = "quantized_full"
FAMILIES = {
    "cosine_rows": {"freq_1": 1, "freq_2": 2, "freq_4": 4, REFERENCE: 8},
    "waypoints": {"time_samples_1": 1, "time_samples_2": 2, "time_samples_4": 4},
    "binning": {f"uniform_{bits}": bits for bits in (1, 2, 3, 4, 8)},
}
OFFICIAL_STATES = 50
EXTENSION_GAP_POINTS = 5.0  # an arm run on states 0-9 extends to all 50 within this gap


def load_episodes(shard_directories: list[Path]) -> dict:
    episodes: dict[tuple[str, str, int], dict[int, dict]] = {}
    for directory in shard_directories:
        for path in sorted(directory.glob("*.json")):
            shard = json.loads(path.read_text())
            protocol = shard["protocol"]
            suite = protocol["suite"]
            if SUITE_SEED.get(suite) != protocol["seed"]:
                continue
            key = (suite, shard_arm(protocol), protocol["task_id"])
            rows = {episode["episode_idx"]: episode for episode in shard["episode_results"]}
            if key in episodes:
                raise ValueError(f"{path} repeats {key}")
            episodes[key] = rows
    return episodes


def cosine_reference(bits: int) -> str:
    """The cosine arm with the smallest payload at or above the given payload."""
    rows = min(rows for rows in FAMILIES["cosine_rows"].values() if rows * VALUES_PER_CHUNK >= bits)
    return next(arm for arm, count in FAMILIES["cosine_rows"].items() if count == rows)


def point(episodes: dict, suite: str, family: str, arm: str, unit: int) -> dict | None:
    if any((suite, arm, task) not in episodes for task in range(OFFICIAL_SCALE_TASK_COUNT)):
        return None
    bits = unit * VALUES_PER_CHUNK
    states = {len(episodes[(suite, arm, task)]) for task in range(OFFICIAL_SCALE_TASK_COUNT)}
    complete = states == {OFFICIAL_STATES}
    record = {
        "suite": suite,
        "family": family,
        "arm": arm,
        "coefficient_bits_per_call": bits,
        "states_per_task": sorted(states),
        "all_official_states": complete,
    }
    if arm == REFERENCE:
        successes = sum(
            episode["success"]
            for task in range(OFFICIAL_SCALE_TASK_COUNT)
            for episode in episodes[(suite, arm, task)].values()
        )
        count = sum(len(episodes[(suite, arm, task)]) for task in range(OFFICIAL_SCALE_TASK_COUNT))
        return record | {
            "episodes": count,
            "successes": successes,
            "success_percentage": 100.0 * successes / count,
            "passes_registered_test": True,
        }
    against_full = contrast_on_arm_states(episodes, suite, arm, REFERENCE)
    record |= {
        "episodes": against_full["paired_episode_count"],
        "successes": against_full["arm_successes"],
        "success_percentage": 100.0
        * against_full["arm_successes"]
        / against_full["paired_episode_count"],
        "quantized_full_success_percentage_same_states": 100.0
        * against_full["reference_successes"]
        / against_full["paired_episode_count"],
        "wins_against_quantized_full": against_full["arm_wins"],
        "losses_against_quantized_full": against_full["arm_losses"],
        "sign_test_p_value_against_quantized_full": against_full["exact_sign_test_p_value"],
    }
    if complete:
        record["registered_non_inferiority_p_value"] = against_full["non_inferiority_p_value"]
        record["passes_registered_test"] = (
            against_full["non_inferiority_p_value"] <= NON_INFERIORITY_LEVEL
        )
    if family != "cosine_rows":
        reference = cosine_reference(bits)
        against_cosine = contrast_on_arm_states(episodes, suite, arm, reference)
        gap = against_cosine["success_delta_points"]
        record |= {
            "cosine_reference": reference,
            "success_delta_points_against_cosine_reference": gap,
            "wins_against_cosine_reference": against_cosine["arm_wins"],
            "losses_against_cosine_reference": against_cosine["arm_losses"],
            "sign_test_p_value_against_cosine_reference": against_cosine["exact_sign_test_p_value"],
        }
        if not complete:
            record["extends"] = gap > -EXTENSION_GAP_POINTS
            record["loses_success_on_pilot"] = (
                gap <= -EXTENSION_GAP_POINTS and against_cosine["exact_sign_test_p_value"] <= 0.05
            )
            record["passes_registered_test"] = False if record["loses_success_on_pilot"] else None
    return record


def analyze(shard_directories: list[Path]) -> dict:
    episodes = load_episodes(shard_directories)
    suites = {}
    for suite in SUITE_SEED:
        points = [
            record
            for family, arms in FAMILIES.items()
            for arm, unit in arms.items()
            if (record := point(episodes, suite, family, arm, unit)) is not None
        ]
        frontier = {}
        for family in FAMILIES:
            # Eight waypoints are the quantized full code, so it closes the waypoint curve.
            passing = [
                record["coefficient_bits_per_call"]
                for record in points
                if record.get("passes_registered_test")
                and (
                    record["family"] == family
                    or (family == "waypoints" and record["arm"] == REFERENCE)
                )
            ]
            frontier[family] = min(passing) if passing else None
        suites[suite] = {
            "seed": SUITE_SEED[suite],
            "points": points,
            "smallest_passing_bits": frontier,
        }
    return {
        "schema": SCHEMA,
        "protocol": "openvla-oft-rate-success-curves-protocol.json",
        "reference": REFERENCE,
        "bits": "coefficient bits per call, 56 values per chunk",
        "suites": suites,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-dir", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    record = analyze(arguments.shard_dir)
    arguments.output.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    for suite, block in record["suites"].items():
        print(suite, block["smallest_passing_bits"])
        for row in block["points"]:
            test = row.get("registered_non_inferiority_p_value")
            print(
                f"  {row['family']:12} {row['coefficient_bits_per_call']:4d} bits "
                f"{row['success_percentage']:5.1f}% of {row['episodes']:3d}"
                + (f"  registered P={test:.4f}" if test is not None else "")
                + ("  extends" if row.get("extends") else "")
                + ("  loses on states 0-9" if row.get("loses_success_on_pilot") else "")
            )


if __name__ == "__main__":
    main()
