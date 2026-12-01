#!/usr/bin/env python3
"""Aggregate the official-scale OpenVLA-OFT task shards: time depth and frequency truncation."""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import analyze_openvla_oft_closed_loop_cost as cost_accounting

import fpe

OFFICIAL_SCALE_SUITE_MACRO = {"libero_spatial": "Spatial", "libero_goal": "Goal"}
OFFICIAL_SCALE_MODE_MACRO = {"depth8": "DepthEight", "prefix-depth4": "PrefixFour"}
OFFICIAL_SCALE_TASK_COUNT = 10
OFFICIAL_SCALE_EPISODES_PER_TASK = 50
OFFICIAL_SCALE_EPISODE_COUNT = OFFICIAL_SCALE_TASK_COUNT * OFFICIAL_SCALE_EPISODES_PER_TASK
FREQUENCY_ARM_BY_ROWS = {1: "freq_1", 8: "quantized_full", 2: "freq_2", 4: "freq_4"}
FREQUENCY_TRUNCATION_ARMS = ("native_full", "time_4", "quantized_full", "freq_2", "freq_4")
FREQUENCY_TRUNCATION_CONTRASTS = (
    ("freq_2", "quantized_full"),
    ("freq_4", "quantized_full"),
    ("quantized_full", "native_full"),
)
NON_INFERIORITY_TOLERANCE_POINTS = 2.0
NON_INFERIORITY_LEVEL = 0.025
OPERATING_POINT_SUITE = "libero_goal"


def validate_paired_shards(named_shards: list[tuple[str, dict]]) -> None:
    identities = {}
    seen = set()
    for name, shard in named_shards:
        if shard.get("schema") != "dsat-openvla-oft-libero-cluster-shard-v1":
            raise ValueError(f"{name} carries schema {shard.get('schema')!r}")
        protocol = shard["protocol"]
        key = (protocol["suite"], shard_arm(protocol), protocol["task_id"])
        if key in seen:
            raise ValueError(f"{name} duplicates {key}")
        seen.add(key)
        indices = [episode["episode_idx"] for episode in shard["episode_results"]]
        if sorted(indices) != list(range(OFFICIAL_SCALE_EPISODES_PER_TASK)):
            raise ValueError(f"{name} requires each official initial-state index 0 through 49")
        if protocol["start_episode"] != 0 or protocol["trials"] != 50:
            raise ValueError(f"{name} requires the complete official initial-state range")
        identity = tuple(
            protocol[field]
            for field in ("seed", "checkpoint_revision", "openvla_oft_revision", "libero_revision")
        )
        previous = identities.setdefault(protocol["suite"], identity)
        if previous != identity:
            raise ValueError(f"{name} has a different seed or source identity within its suite")
        for episode in shard["episode_results"]:
            if episode["task_id"] != protocol["task_id"]:
                raise ValueError(f"{name} contains an episode from another task")
            if not isinstance(episode["success"], bool):
                raise ValueError(f"{name} requires Boolean episode success values")
            if protocol.get("frequency_rows") is not None:
                if episode.get("frequency_rows") != protocol["frequency_rows"]:
                    raise ValueError(f"{name} has inconsistent frequency-row metadata")
                if episode["open_loop_steps"] != 8:
                    raise ValueError(f"{name} frequency execution requires an eight-step horizon")
            if protocol.get("time_samples") is not None:
                if episode.get("time_samples") != protocol["time_samples"]:
                    raise ValueError(f"{name} has inconsistent time-sample metadata")
                if episode["open_loop_steps"] != 8:
                    raise ValueError(f"{name} time-sample execution requires an eight-step horizon")


def shard_arm(protocol: dict) -> str:
    if protocol.get("preserve_quantized_gripper"):
        return "discrete_gripper"
    if protocol.get("time_samples") is not None:
        return f"time_samples_{protocol['time_samples']}"
    if protocol.get("uniform_bits") is not None:
        return f"uniform_{protocol['uniform_bits']}"
    frequency_rows = protocol.get("frequency_rows")
    if frequency_rows is not None:
        return FREQUENCY_ARM_BY_ROWS[frequency_rows]
    return "time_4" if protocol.get("open_loop_steps") == 4 else "native_full"


def shard_cost_accounting_row(source_name: str, shard: dict) -> dict:
    if shard.get("schema") != "dsat-openvla-oft-libero-cluster-shard-v1":
        raise ValueError(f"unrecognized OpenVLA-OFT shard schema {shard.get('schema')!r}")
    protocol = shard["protocol"]
    episode_results = shard["episode_results"]
    open_loop_steps = protocol.get("open_loop_steps")
    execution_depth = open_loop_steps if open_loop_steps is not None else 8
    execution_semantics = "prefix-depth" if execution_depth == 4 else "full-chunk"
    evaluation = {"generated_action_chunk_length": 8}
    run = {
        "suite": protocol["suite"],
        "task_id": protocol["task_id"],
        "execution_depth": execution_depth,
        "execution_semantics": execution_semantics,
        "costs": {
            "action_call_count": {
                "total": sum(episode["action_call_count"] for episode in episode_results)
            },
            "environment_step_count": {
                "total": sum(episode["environment_step_count"] for episode in episode_results)
            },
        },
        "episodes_requested": protocol["trials"] - protocol["start_episode"],
        "episodes_completed": len(episode_results),
        "successes": sum(episode["success"] for episode in episode_results),
        "success_rate": shard["shard_result"]["success_rate"],
    }
    return cost_accounting.cost_accounting_row(source_name, evaluation, run)


PAIRED_INTERVAL_NORMAL_QUANTILE = 1.959963984540054


def exact_sign_test_p_value(wins: int, losses: int) -> float:
    discordant = wins + losses
    if discordant == 0:
        return 1.0
    tail = sum(math.comb(discordant, count) for count in range(min(wins, losses) + 1))
    return min(1.0, 2 * tail / 2**discordant)


def paired_success_difference(named_shards: list[tuple[str, dict]], suite: str) -> dict:
    outcomes: dict[tuple[int, str], dict[int, bool]] = {}
    for _, shard in named_shards:
        protocol = shard["protocol"]
        if protocol["suite"] != suite:
            continue
        mode = "prefix-depth4" if protocol.get("open_loop_steps") == 4 else "depth8"
        outcomes[(protocol["task_id"], mode)] = {
            episode["episode_idx"]: bool(episode["success"]) for episode in shard["episode_results"]
        }
    wins = losses = pairs = 0
    for task_id in sorted({task_id for task_id, _ in outcomes}):
        depth8 = outcomes[(task_id, "depth8")]
        prefix4 = outcomes[(task_id, "prefix-depth4")]
        if set(depth8) != set(prefix4):
            raise ValueError(f"{suite} task {task_id} depths cover different initial states")
        for index in depth8:
            pairs += 1
            wins += prefix4[index] and not depth8[index]
            losses += depth8[index] and not prefix4[index]
    difference = (wins - losses) / pairs
    standard_error = math.sqrt(wins + losses - (wins - losses) ** 2 / pairs) / pairs
    half_width = PAIRED_INTERVAL_NORMAL_QUANTILE * standard_error
    return {
        "paired_episode_count": pairs,
        "prefix_wins": wins,
        "prefix_losses": losses,
        "exact_sign_test_p_value": exact_sign_test_p_value(wins, losses),
        "paired_success_delta_interval_points": [
            100.0 * (difference - half_width),
            100.0 * (difference + half_width),
        ],
    }


def aggregate_official_scale(named_shards: list[tuple[str, dict]]) -> dict:
    validate_paired_shards(named_shards)
    rows = [shard_cost_accounting_row(name, shard) for name, shard in named_shards]
    groups: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        if row["suite"] not in OFFICIAL_SCALE_SUITE_MACRO:
            raise ValueError(f"official-scale table does not cover suite {row['suite']!r}")
        groups.setdefault((row["suite"], row["execution_mode"]), []).append(row)
    expected_groups = {
        (suite, mode) for suite in OFFICIAL_SCALE_SUITE_MACRO for mode in OFFICIAL_SCALE_MODE_MACRO
    }
    if set(groups) != expected_groups:
        missing = sorted(expected_groups - set(groups))
        raise ValueError(f"official-scale table is missing suite/mode groups: {missing}")
    summaries = []
    for (suite, mode), group_rows in sorted(groups.items()):
        task_ids = {row["task_id"] for row in group_rows}
        if (
            len(task_ids) != OFFICIAL_SCALE_TASK_COUNT
            or len(group_rows) != OFFICIAL_SCALE_TASK_COUNT
        ):
            raise ValueError(f"{suite} {mode} requires exactly {OFFICIAL_SCALE_TASK_COUNT} tasks")
        episode_count = sum(row["episodes_completed"] for row in group_rows)
        if episode_count != OFFICIAL_SCALE_EPISODE_COUNT:
            raise ValueError(
                f"{suite} {mode} has {episode_count} completed episodes, "
                f"needs {OFFICIAL_SCALE_EPISODE_COUNT}"
            )
        successes = sum(row["successes"] for row in group_rows)
        summaries.append(
            {
                "suite": suite,
                "execution_mode": mode,
                "task_count": len(task_ids),
                "episode_count": episode_count,
                "successes": successes,
                "success_percentage": 100.0 * successes / episode_count,
                "policy_calls": sum(row["policy_calls"] for row in group_rows),
                "transmitted_bits": sum(row["transmitted_bits"] for row in group_rows),
            }
        )
    by_key = {(row["suite"], row["execution_mode"]): row for row in summaries}
    ratios = []
    for suite in sorted(OFFICIAL_SCALE_SUITE_MACRO):
        depth8 = by_key[(suite, "depth8")]
        prefix4 = by_key[(suite, "prefix-depth4")]
        ratios.append(
            {
                "suite": suite,
                "call_ratio": prefix4["policy_calls"] / depth8["policy_calls"],
                "bit_ratio": prefix4["transmitted_bits"] / depth8["transmitted_bits"],
                "success_delta": prefix4["success_percentage"] - depth8["success_percentage"],
                **paired_success_difference(named_shards, suite),
            }
        )
    return {
        "schema": "openvla-oft-official-scale-v1",
        "transmitted_bits_by_received_row_count": (
            cost_accounting.TRANSMITTED_BITS_BY_RECEIVED_ROW_COUNT
        ),
        "task_count_per_suite": OFFICIAL_SCALE_TASK_COUNT,
        "episode_count_per_suite_mode": OFFICIAL_SCALE_EPISODE_COUNT,
        "suite_count": len(OFFICIAL_SCALE_SUITE_MACRO),
        "summaries": summaries,
        "ratios": ratios,
    }


def episode_payload_bits(arm: str, episode: dict) -> int:
    if "payload_bits" in episode:
        return episode["payload_bits"]
    received_rows = 4 if arm == "time_4" else 8
    return episode["action_call_count"] * cost_accounting.transmitted_bits_for_row_count(
        received_rows
    )


def one_sided_sign_flip_p_value(task_differences: list[float], shift: float) -> float:
    """Exact sign-flip P: the share of the 2^n sign assignments whose sum reaches the observed one.

    Success differences sit on a grid of episode fractions, so the distribution of the signed sum is
    built value by value over its distinct sums, which keeps 30 task-seed units exact and fast.
    """
    shifted = [difference + shift for difference in task_differences]
    observed = sum(shifted)
    counts = {0.0: 1}
    for value in shifted:
        following: dict[float, int] = {}
        for total, count in counts.items():
            for signed in (total + value, total - value):
                key = round(signed, 6)
                following[key] = following.get(key, 0) + count
        counts = following
    exceeding = sum(count for total, count in counts.items() if total >= observed - 1e-4)
    return exceeding / 2 ** len(shifted)


def frequency_contrast(
    episodes: dict[tuple[str, str, int], dict[int, dict]], suite: str, arm: str, reference: str
) -> dict:
    wins = losses = pairs = 0
    task_differences = []
    for task_id in range(OFFICIAL_SCALE_TASK_COUNT):
        arm_episodes = episodes[(suite, arm, task_id)]
        reference_episodes = episodes[(suite, reference, task_id)]
        if set(arm_episodes) != set(reference_episodes):
            raise ValueError(f"{suite} task {task_id} {arm} and {reference} differ in states")
        for index, episode in arm_episodes.items():
            pairs += 1
            wins += episode["success"] and not reference_episodes[index]["success"]
            losses += reference_episodes[index]["success"] and not episode["success"]
        task_differences.append(
            100.0
            * (
                sum(episode["success"] for episode in arm_episodes.values()) / len(arm_episodes)
                - sum(episode["success"] for episode in reference_episodes.values())
                / len(reference_episodes)
            )
        )
    non_inferiority_p_value = one_sided_sign_flip_p_value(
        task_differences, NON_INFERIORITY_TOLERANCE_POINTS
    )
    return {
        "suite": suite,
        "arm": arm,
        "reference": reference,
        "paired_episode_count": pairs,
        "arm_wins": wins,
        "arm_losses": losses,
        "exact_sign_test_p_value": exact_sign_test_p_value(wins, losses),
        "success_delta_points": sum(task_differences) / len(task_differences),
        "task_success_differences_points": task_differences,
        "non_inferiority_tolerance_points": NON_INFERIORITY_TOLERANCE_POINTS,
        "non_inferiority_p_value": non_inferiority_p_value,
        "non_inferior": non_inferiority_p_value <= NON_INFERIORITY_LEVEL,
    }


def aggregate_frequency_truncation(named_shards: list[tuple[str, dict]]) -> dict:
    validate_paired_shards(named_shards)
    arms = FREQUENCY_TRUNCATION_ARMS
    requested_contrasts = FREQUENCY_TRUNCATION_CONTRASTS
    episodes: dict[tuple[str, str, int], dict[int, dict]] = {}
    for name, shard in named_shards:
        if shard.get("schema") != "dsat-openvla-oft-libero-cluster-shard-v1":
            raise ValueError(f"{name} carries schema {shard.get('schema')!r}")
        protocol = shard["protocol"]
        key = (protocol["suite"], shard_arm(protocol), protocol["task_id"])
        if key in episodes:
            raise ValueError(f"{name} duplicates {key}")
        episodes[key] = {episode["episode_idx"]: episode for episode in shard["episode_results"]}
    expected = {
        (suite, arm, task_id)
        for suite in OFFICIAL_SCALE_SUITE_MACRO
        for arm in arms
        for task_id in range(OFFICIAL_SCALE_TASK_COUNT)
    }
    if set(episodes) != expected:
        raise ValueError(
            f"frequency truncation is missing shards: {sorted(expected - set(episodes))}"
        )
    summaries = []
    for suite in sorted(OFFICIAL_SCALE_SUITE_MACRO):
        for arm in arms:
            arm_episodes = [
                episode
                for task_id in range(OFFICIAL_SCALE_TASK_COUNT)
                for episode in episodes[(suite, arm, task_id)].values()
            ]
            if len(arm_episodes) != OFFICIAL_SCALE_EPISODE_COUNT:
                raise ValueError(f"{suite} {arm} has {len(arm_episodes)} episodes")
            policy_calls = sum(episode["action_call_count"] for episode in arm_episodes)
            payload_bits = sum(episode_payload_bits(arm, episode) for episode in arm_episodes)
            successes = sum(episode["success"] for episode in arm_episodes)
            summaries.append(
                {
                    "suite": suite,
                    "arm": arm,
                    "episode_count": len(arm_episodes),
                    "policy_calls": policy_calls,
                    "payload_bits": payload_bits,
                    "payload_bits_per_call": payload_bits / policy_calls,
                    "payload_bits_measured": arm in FREQUENCY_ARM_BY_ROWS.values()
                    or arm.startswith("time_samples"),
                    "successes": successes,
                    "success_percentage": 100.0 * successes / len(arm_episodes),
                }
            )
    contrasts = [
        frequency_contrast(episodes, suite, arm, reference)
        for suite in sorted(OFFICIAL_SCALE_SUITE_MACRO)
        for arm, reference in requested_contrasts
    ]
    by_key = {(row["suite"], row["arm"]): row for row in summaries}
    goal_gap = (
        by_key[(OPERATING_POINT_SUITE, "quantized_full")]["success_percentage"]
        - by_key[(OPERATING_POINT_SUITE, "freq_2")]["success_percentage"]
    )
    return {
        "schema": "openvla-oft-frequency-truncation-v1",
        "preregistration": "openvla-oft-frequency-truncation-preregistration.json",
        "task_count_per_suite": OFFICIAL_SCALE_TASK_COUNT,
        "episode_count_per_suite_arm": OFFICIAL_SCALE_EPISODE_COUNT,
        "summaries": summaries,
        "contrasts": contrasts,
        "operating_point": "freq_4" if goal_gap > NON_INFERIORITY_TOLERANCE_POINTS else "freq_2",
    }


SECOND_SEED_SUITES = ("libero_spatial", "libero_10")
SECOND_SEED_ARMS = ("quantized_full", "freq_2", "freq_4")


def episodes_by_key(named_shards: list[tuple[str, dict]], seed: int) -> dict:
    episodes: dict[tuple[str, str, int], dict[int, dict]] = {}
    for name, shard in named_shards:
        protocol = shard["protocol"]
        if (
            shard.get("schema") != "dsat-openvla-oft-libero-cluster-shard-v1"
            or protocol["seed"] != seed
        ):
            raise ValueError(f"{name} is not a seed-{seed} OpenVLA-OFT shard")
        key = (protocol["suite"], shard_arm(protocol), protocol["task_id"])
        if key in episodes:
            raise ValueError(f"{name} duplicates {key}")
        episodes[key] = {episode["episode_idx"]: episode for episode in shard["episode_results"]}
    return episodes


def contrast_on_arm_states(episodes: dict, suite: str, arm: str, reference: str) -> dict:
    """Pair the arm with its reference on the initial states the arm ran (0-9 or all 50)."""
    restricted = {}
    for task_id in range(OFFICIAL_SCALE_TASK_COUNT):
        states = episodes[(suite, arm, task_id)]
        restricted[(suite, arm, task_id)] = states
        restricted[(suite, reference, task_id)] = {
            index: episodes[(suite, reference, task_id)][index] for index in states
        }
    contrast = frequency_contrast(restricted, suite, arm, reference)
    reference_successes = sum(
        episode["success"]
        for task_id in range(OFFICIAL_SCALE_TASK_COUNT)
        for episode in restricted[(suite, reference, task_id)].values()
    )
    contrast["arm_successes"] = reference_successes + contrast["arm_wins"] - contrast["arm_losses"]
    contrast["reference_successes"] = reference_successes
    return contrast


def call_time_summary(episodes: dict, suite: str, arm: str) -> dict:
    def quantiles(values: list[float]) -> dict:
        ordered = sorted(values)
        if not ordered:
            return {}
        return {
            "calls": len(ordered),
            "median_ms": 1000 * ordered[len(ordered) // 2],
            "p90_ms": 1000 * ordered[int(0.9 * (len(ordered) - 1))],
        }

    rows = [
        episode
        for task_id in range(OFFICIAL_SCALE_TASK_COUNT)
        for episode in episodes[(suite, arm, task_id)].values()
    ]
    return {
        "policy": quantiles([t for row in rows for t in row.get("policy_seconds_per_call", [])]),
        "codec": quantiles([t for row in rows for t in row.get("codec_seconds_per_call", [])]),
    }


def arm_summary(episodes: dict, suite: str, arm: str) -> dict:
    rows = [
        episode
        for task_id in range(OFFICIAL_SCALE_TASK_COUNT)
        for episode in episodes[(suite, arm, task_id)].values()
    ]
    calls = sum(row["action_call_count"] for row in rows)
    bits = sum(row.get("payload_bits", 0) for row in rows)
    successes = sum(row["success"] for row in rows)
    return {
        "suite": suite,
        "arm": arm,
        "episode_count": len(rows),
        "successes": successes,
        "success_percentage": 100.0 * successes / len(rows),
        "policy_calls": calls,
        "payload_bits_per_call": bits / calls,
        "call_time": call_time_summary(episodes, suite, arm),
    }


def aggregate_second_seed(
    seed8_shards: list[tuple[str, dict]], seed7_shards: list[tuple[str, dict]]
) -> dict:
    """openvla-oft-second-seed-protocol.json, the registered test at seed 8 and over both seeds."""
    seed8 = episodes_by_key(seed8_shards, 8)
    seed7 = episodes_by_key(seed7_shards, 7)
    contrasts = []
    for suite in SECOND_SEED_SUITES:
        for arm in ("freq_2", "freq_4"):
            at_seed8 = frequency_contrast(seed8, suite, arm, "quantized_full")
            at_seed7 = frequency_contrast(seed7, suite, arm, "quantized_full")
            pooled = (
                at_seed7["task_success_differences_points"]
                + at_seed8["task_success_differences_points"]
            )
            pooled_p = one_sided_sign_flip_p_value(pooled, NON_INFERIORITY_TOLERANCE_POINTS)
            contrasts.append(
                {
                    **at_seed8,
                    "seed7_non_inferiority_p_value": at_seed7["non_inferiority_p_value"],
                    "pooled_task_seed_units": len(pooled),
                    "pooled_success_delta_points": sum(pooled) / len(pooled),
                    "pooled_non_inferiority_p_value": pooled_p,
                    "pooled_non_inferior": pooled_p <= NON_INFERIORITY_LEVEL,
                }
            )
    by_key = {(row["suite"], row["arm"]): row for row in contrasts}
    return {
        "schema": "openvla-oft-second-seed-v1",
        "protocol": "openvla-oft-second-seed-protocol.json",
        "summaries": [
            arm_summary(seed8, suite, arm)
            for suite in SECOND_SEED_SUITES
            for arm in SECOND_SEED_ARMS
        ],
        "contrasts": contrasts,
        "decision": {
            "spatial_replicates": by_key[("libero_spatial", "freq_2")]["non_inferior"]
            and by_key[("libero_spatial", "freq_4")]["non_inferior"],
            "libero10_replicates": by_key[("libero_10", "freq_4")]["non_inferior"],
        },
    }


def aggregate_every_chunk_extensions(
    named_shards: list[tuple[str, dict]], reported_goal: Path | None = None
) -> dict:
    """openvla-oft-every-chunk-extensions-protocol.json over the new and paired reference shards.

    `reported_goal` is the reported seed-7 record (openvla-oft-frequency-truncation-v1.json); its
    Goal two-row differences pooled with seed 8 give the same test on the reported runtime.
    """
    by_seed = {
        seed: episodes_by_key(
            [(name, shard) for name, shard in named_shards if shard["protocol"]["seed"] == seed],
            seed,
        )
        for seed in (7, 8)
    }
    seed7, seed8 = by_seed[7], by_seed[8]

    def gap(row: dict) -> float:
        return 100.0 * (row["arm_successes"] - row["reference_successes"]) / row["paired_episode_count"]

    goal = {arm: frequency_contrast(seed8, "libero_goal", arm, "quantized_full")
            for arm in ("freq_2", "freq_4")}
    goal_seed7 = frequency_contrast(seed7, "libero_goal", "freq_2", "quantized_full")
    pooled = goal_seed7["task_success_differences_points"] + goal["freq_2"]["task_success_differences_points"]
    pooled_p = one_sided_sign_flip_p_value(pooled, NON_INFERIORITY_TOLERANCE_POINTS)
    goal_second_seed = {
        "summaries": [arm_summary(seed8, "libero_goal", arm)
                      for arm in ("quantized_full", "freq_2", "freq_4")],
        "contrasts": list(goal.values()),
        "seed7_freq_2": goal_seed7,
        "pooled_task_seed_units": len(pooled),
        "pooled_success_delta_points": sum(pooled) / len(pooled),
        "pooled_non_inferiority_p_value": pooled_p,
        "decision": {
            "goal_replicates": goal["freq_2"]["non_inferior"],
            "pooled_non_inferior": pooled_p <= NON_INFERIORITY_LEVEL,
        },
    }
    if reported_goal is not None:
        reported = next(
            row
            for row in json.loads(reported_goal.read_text())["contrasts"]
            if (row["suite"], row["arm"], row["reference"])
            == ("libero_goal", "freq_2", "quantized_full")
        )
        pooled_reported = (
            reported["task_success_differences_points"]
            + goal["freq_2"]["task_success_differences_points"]
        )
        reported_p = one_sided_sign_flip_p_value(
            pooled_reported, NON_INFERIORITY_TOLERANCE_POINTS
        )
        goal_second_seed["pooled_with_reported_seed7"] = {
            "source": reported_goal.name,
            "seed7_non_inferiority_p_value": reported["non_inferiority_p_value"],
            "seed7_success_delta_points": reported["success_delta_points"],
            "pooled_success_delta_points": sum(pooled_reported) / len(pooled_reported),
            "pooled_non_inferiority_p_value": reported_p,
            "pooled_non_inferior": reported_p <= NON_INFERIORITY_LEVEL,
        }

    one_row = {}
    for suite, episodes in (("libero_spatial", seed7), ("libero_goal", seed7), ("libero_10", seed8)):
        against_full = contrast_on_arm_states(episodes, suite, "freq_1", "quantized_full")
        against_two = contrast_on_arm_states(episodes, suite, "freq_1", "freq_2")
        two_rows = frequency_contrast(episodes, suite, "freq_2", "quantized_full")
        one_row[suite] = {
            "summary": arm_summary(episodes, suite, "freq_1"),
            "against_quantized_full": against_full,
            "against_freq_2": against_two,
            "decision": {
                "row_count_governs": (
                    gap(against_full) <= -5.0 and against_full["exact_sign_test_p_value"] <= 0.05
                )
                or (not against_full["non_inferior"] and two_rows["non_inferior"]),
                "one_row_operating_point": against_full["non_inferior"],
            },
        }

    long_horizon = {
        (arm, reference): contrast_on_arm_states(seed8, "libero_10", arm, reference)
        for arm, reference in (
            ("time_samples_4", "freq_4"),
            ("uniform_4", "freq_4"),
            ("freq_4", "quantized_full"),
            ("time_samples_4", "quantized_full"),
            ("uniform_4", "quantized_full"),
        )
    }
    waypoints = long_horizon[("time_samples_4", "freq_4")]
    uniform = long_horizon[("uniform_4", "freq_4")]
    waypoints_full = long_horizon[("time_samples_4", "quantized_full")]
    libero10_equal_bits = {
        "coefficient_bits_per_call": {"freq_4": 224, "time_samples_4": 224, "uniform_4": 224,
                                      "quantized_full": 448},
        "summaries": [arm_summary(seed8, "libero_10", arm)
                      for arm in ("quantized_full", "freq_4", "time_samples_4", "uniform_4")],
        "contrasts": list(long_horizon.values()),
        "uniform_4_states_per_task": sorted(
            {len(seed8[("libero_10", "uniform_4", task)]) for task in range(OFFICIAL_SCALE_TASK_COUNT)}
        ),
        "decision": {
            "waypoints_equal": abs(gap(waypoints)) <= 1.0 and waypoints_full["non_inferior"],
            "waypoints_worse": (
                gap(waypoints) <= -2.0 and waypoints["exact_sign_test_p_value"] <= 0.05
            )
            or not waypoints_full["non_inferior"],
            "uniform_worse": gap(uniform) <= -5.0 and uniform["exact_sign_test_p_value"] <= 0.05,
            "uniform_extends": gap(uniform) >= -5.0,
        },
    }

    object_contrasts = {
        arm: frequency_contrast(seed7, "libero_object", arm, "quantized_full")
        for arm in ("freq_2", "freq_4", "native_full")
    }
    libero_object = {
        "summaries": [arm_summary(seed7, "libero_object", arm)
                      for arm in ("native_full", "quantized_full", "freq_2", "freq_4")],
        "contrasts": list(object_contrasts.values()),
        "decision": {
            "operating_point_rows": 2 if object_contrasts["freq_2"]["non_inferior"]
            else 4 if object_contrasts["freq_4"]["non_inferior"] else None,
        },
    }
    result = {
        "schema": "openvla-oft-every-chunk-extensions-v1",
        "protocol": "openvla-oft-every-chunk-extensions-protocol.json",
        "goal_second_seed": goal_second_seed,
        "one_row": one_row,
        "libero10_equal_bits": libero10_equal_bits,
        "libero_object": libero_object,
    }
    # openvla-oft-libero10-coded-equal-bits-protocol.json: 2-bit and 3-bit binning at
    # or below four rows' coded size.
    coded_arms = {}
    for arm in ("uniform_2", "uniform_3"):
        if ("libero_10", arm, 0) not in seed8:
            continue
        coded = {
            reference: contrast_on_arm_states(seed8, "libero_10", arm, reference)
            for reference in ("freq_4", "quantized_full")
        }
        coded_arms[arm] = {
            "summary": arm_summary(seed8, "libero_10", arm),
            "contrasts": list(coded.values()),
            "states_per_task": sorted(
                {len(seed8[("libero_10", arm, task)]) for task in range(OFFICIAL_SCALE_TASK_COUNT)}
            ),
            "decision": {
                "binning_loses": gap(coded["freq_4"]) <= -5.0
                and coded["freq_4"]["exact_sign_test_p_value"] <= 0.05,
                "binning_extends": gap(coded["freq_4"]) >= -5.0,
            },
        }
    if coded_arms:
        result["libero10_coded_equal_bits"] = {
            "protocol": "openvla-oft-libero10-coded-equal-bits-protocol.json",
            "arms": coded_arms,
        }
    # openvla-oft-goal-third-seed-protocol.json: Goal at seed 9, over 30 task-seed units.
    seed9_shards = [(name, shard) for name, shard in named_shards if shard["protocol"]["seed"] == 9]
    if seed9_shards:
        if reported_goal is None:
            raise ValueError("the Goal third seed pools with the reported seed-7 record")
        seed9 = episodes_by_key(seed9_shards, 9)
        third = {
            arm: frequency_contrast(seed9, "libero_goal", arm, "quantized_full")
            for arm in ("freq_2", "freq_4")
        }
        reported_rows = {
            row["arm"]: row
            for row in json.loads(reported_goal.read_text())["contrasts"]
            if (row["suite"], row["reference"]) == ("libero_goal", "quantized_full")
        }

        def pooled_test(units: list[float]) -> dict:
            p_value = one_sided_sign_flip_p_value(units, NON_INFERIORITY_TOLERANCE_POINTS)
            return {
                "task_seed_units": len(units),
                "pooled_success_delta_points": sum(units) / len(units),
                "pooled_non_inferiority_p_value": p_value,
                "pooled_non_inferior": p_value <= NON_INFERIORITY_LEVEL,
            }

        def later(arm: str) -> list[float]:
            return (
                goal[arm]["task_success_differences_points"]
                + third[arm]["task_success_differences_points"]
            )

        pooled = {
            arm: {
                "with_reported_seed7": pooled_test(
                    reported_rows[arm]["task_success_differences_points"] + later(arm)
                )
            }
            for arm in ("freq_2", "freq_4")
        }
        pooled["freq_2"]["with_rebuilt_seed7"] = pooled_test(
            goal_seed7["task_success_differences_points"] + later("freq_2")
        )
        result["goal_third_seed"] = {
            "protocol": "openvla-oft-goal-third-seed-protocol.json",
            "summaries": [
                arm_summary(seed9, "libero_goal", arm)
                for arm in ("quantized_full", "freq_2", "freq_4")
            ],
            "contrasts": list(third.values()),
            "pooled": pooled,
            "decision": {
                f"{word}_rows_keep_goal": pooled[arm]["with_reported_seed7"]["pooled_non_inferior"]
                for arm, word in (("freq_2", "two"), ("freq_4", "four"))
            },
        }
    return result


LIBERO10_TIME_CONTRASTS = (
    ("time_4", "native_full"),
    ("time_4", "native_full_rerun"),
    ("native_full_rerun", "native_full"),
)


def aggregate_libero10_time_truncation(
    reference_shards: list[tuple[str, dict]], new_shards: list[tuple[str, dict]]
) -> dict:
    """LIBERO-10 time truncation at depth four and the native rerun of its runtime, paired with the stored native episodes
    of the every-chunk table (openvla-oft-libero10-time-truncation-protocol.json)."""
    validate_paired_shards(reference_shards)
    validate_paired_shards(new_shards)
    fields = ("seed", "checkpoint_revision", "openvla_oft_revision", "libero_revision")
    identities = {tuple(shard["protocol"][field] for field in fields) for _, shard in [*reference_shards, *new_shards]}
    if len(identities) != 1:
        raise ValueError(f"the LIBERO-10 shards mix seeds or source identities: {sorted(identities)}")
    episodes: dict[tuple[str, str, int], dict[int, dict]] = {}
    for group, named in (("reference", reference_shards), ("new", new_shards)):
        for name, shard in named:
            protocol = shard["protocol"]
            arm = shard_arm(protocol)
            if group == "reference" and arm != "native_full":
                continue
            if group == "new":
                arm = {"native_full": "native_full_rerun", "time_4": "time_4"}[arm]
            if protocol["suite"] != "libero_10":
                raise ValueError(f"{name} is not a LIBERO-10 shard")
            episodes[("libero_10", arm, protocol["task_id"])] = {
                episode["episode_idx"]: episode for episode in shard["episode_results"]
            }
    arms = ("native_full", "native_full_rerun", "time_4")
    expected = {("libero_10", arm, task) for arm in arms for task in range(OFFICIAL_SCALE_TASK_COUNT)}
    if set(episodes) != expected:
        raise ValueError(f"LIBERO-10 time truncation is missing shards: {sorted(expected - set(episodes))}")
    summaries = []
    for arm in arms:
        found = [episode for task in range(OFFICIAL_SCALE_TASK_COUNT) for episode in episodes[("libero_10", arm, task)].values()]
        calls = sum(episode["action_call_count"] for episode in found)
        bits = sum(episode_payload_bits("time_4" if arm == "time_4" else "native_full", episode) for episode in found)
        successes = sum(episode["success"] for episode in found)
        summaries.append({
            "suite": "libero_10", "arm": arm, "episode_count": len(found), "policy_calls": calls, "payload_bits": bits,
            "payload_bits_per_call": bits / calls, "payload_bits_measured": False, "successes": successes,
            "success_percentage": 100.0 * successes / len(found),
        })
    contrasts = []
    for arm, reference in LIBERO10_TIME_CONTRASTS:
        contrast = frequency_contrast(episodes, "libero_10", arm, reference)
        for key in tuple(contrast):
            if key.startswith("non_inferior"):
                del contrast[key]  # no non-inferiority test was registered for these contrasts
        contrasts.append(contrast)
    rerun = episodes
    agreement = {
        "identical_outcome_and_calls": sum(
            rerun[("libero_10", "native_full_rerun", task)][index]["success"] == episode["success"]
            and rerun[("libero_10", "native_full_rerun", task)][index]["action_call_count"] == episode["action_call_count"]
            for task in range(OFFICIAL_SCALE_TASK_COUNT)
            for index, episode in rerun[("libero_10", "native_full", task)].items()
        ),
        "paired_episode_count": OFFICIAL_SCALE_EPISODE_COUNT,
    }
    return {
        "schema": "openvla-oft-libero10-time-truncation-v1",
        "protocol": "openvla-oft-libero10-time-truncation-protocol.json",
        "task_count_per_suite": OFFICIAL_SCALE_TASK_COUNT,
        "episode_count_per_suite_arm": OFFICIAL_SCALE_EPISODE_COUNT,
        "summaries": summaries,
        "contrasts": contrasts,
        "runtime_agreement": agreement,
    }


PRECISION_DIAGNOSTIC_FIELDS = (
    "codec_encode_seconds", "codec_decode_seconds",
    "quantization_error_l2", "reconstruction_error_l2",
)


def precision_episode(action: dict, coordinate: tuple, plan: dict, source: str) -> dict:
    if (
        not isinstance(action["success"], bool)
        or action["task_id"] != coordinate[0]
        or action["frequency_rows"] != coordinate[2]
        or action["episode_idx"] not in plan["initial_state_indices"]
        or action["open_loop_steps"] != plan["runtime"]["open_loop_steps"]
        or action["preserve_quantized_gripper"]
    ):
        raise ValueError(f"{source} changes the episode execution coordinate")
    payloads = action["spectral_payloads"]
    if len(payloads) != action["action_call_count"] or not payloads:
        raise ValueError(f"{source} has an inconsistent action-call count")
    bits = []
    for payload in payloads:
        if (
            payload["quantization_scale"] != coordinate[1]
            or payload["frequency_rows"] != coordinate[2]
            or payload["revealed_frequencies"] != list(range(coordinate[2]))
            or any(not math.isfinite(payload[key]) or payload[key] < 0
                   for key in PRECISION_DIAGNOSTIC_FIELDS)
        ):
            raise ValueError(f"{source} has an invalid spectral payload")
        code = fpe.encode_quantized(
            payload["quantized_coefficients"], binding="0" * 64, scale=coordinate[1]
        )
        if (code.horizon, code.action_dim) != (plan["runtime"]["open_loop_steps"], 7):
            raise ValueError(f"{source} changes the action-chunk shape")
        replayed_bits = code.bits(coordinate[2])
        if (
            replayed_bits != payload["payload_bits"]
            or code.bits(code.horizon) != payload["full_code_bits"]
        ):
            raise ValueError(f"{source} changes the coefficient-replayed packet length")
        bits.append(replayed_bits)
    if bits != action["payload_bits_per_call"] or sum(bits) != action["payload_bits"]:
        raise ValueError(f"{source} has inconsistent serialized bit accounting")
    return {
        "task_id": coordinate[0], "quantization_scale": coordinate[1],
        "frequency_rows": coordinate[2], "episode_idx": action["episode_idx"],
        "success": action["success"], "payload_bits": sum(bits),
        "policy_calls": len(payloads), "source": source,
        **{f"mean_{key}": sum(p[key] for p in payloads) / len(payloads)
           for key in PRECISION_DIAGNOSTIC_FIELDS},
    }


def aggregate_precision_prefix(named_shards: list[tuple[str, dict]], plan: dict) -> dict:
    expected = set(itertools.product(
        plan["task_ids"], plan["quantization_scales"], plan["frequency_rows"]
    ))
    states = set(plan["initial_state_indices"])
    coordinates = {}
    failed = []
    episodes = []
    runtime_versions = None
    elapsed_seconds = 0.0
    for name, shard in sorted(named_shards):
        if shard.get("schema") != "dsat-openvla-oft-libero-cluster-shard-v1":
            raise ValueError(f"{name} carries an unsupported precision shard schema")
        if shard.get("status") == "failed":
            recovered, unrecovered, identities = [], [], set()
            for action in shard.get("completed_episode_actions", []):
                try:
                    coordinate = (action["task_id"],
                                  action["spectral_payloads"][0]["quantization_scale"],
                                  action["frequency_rows"])
                    identity = (*coordinate, action["episode_idx"])
                    if (shard["suite"] != plan["suite"]
                            or shard["task_id"] != coordinate[0]
                            or coordinate not in expected or identity in identities):
                        raise ValueError("Partial episode identity is outside the frozen panel")
                    recovered.append(precision_episode(action, coordinate, plan, name))
                    identities.add(identity)
                except (KeyError, IndexError, TypeError, ValueError) as error:
                    unrecovered.append({"episode_idx": action.get("episode_idx"),
                                        "error": str(error)})
            failed.append({"source": name, "error": shard.get("error"),
                           "completed_episodes": recovered,
                           "unrecovered_episode_records": unrecovered,
                           "identity_scope": "Recorded task, scale, rows and initial-state index"})
            continue
        protocol = shard["protocol"]
        coordinate = (
            protocol["task_id"], protocol["quantization_scale"], protocol["frequency_rows"]
        )
        if coordinate not in expected or coordinate in coordinates:
            raise ValueError(f"{name} has an unexpected or duplicate precision coordinate")
        for field, value in {
            "suite": plan["suite"], "seed": plan["seed"], "start_episode": min(states),
            "trials": len(states), "preserve_quantized_gripper": False,
            **{key: plan["runtime"][key] for key in (
                "checkpoint_revision", "openvla_oft_revision", "libero_revision"
            )},
        }.items():
            if protocol[field] != value:
                raise ValueError(f"{name} changes the frozen {field}")
        if runtime_versions is None:
            runtime_versions = shard["runtime"]
        if shard["runtime"] != runtime_versions:
            raise ValueError(f"{name} changes the software runtime")
        recorded = {episode["episode_idx"]: episode for episode in shard["episode_results"]}
        actions = {episode["episode_idx"]: episode for episode in shard["episode_actions"]}
        if (
            set(recorded) != states or set(actions) != states
            or len(recorded) != len(shard["episode_results"])
            or len(actions) != len(shard["episode_actions"])
        ):
            raise ValueError(f"{name} requires every frozen initial state exactly once")
        coordinates[coordinate] = name
        elapsed_seconds += shard["elapsed_seconds"]
        for index in sorted(states):
            episode, action = recorded[index], actions[index]
            for field in (
                "success", "task_id", "frequency_rows", "open_loop_steps",
                "action_call_count", "payload_bits", "payload_bits_per_call",
            ):
                if episode[field] != action[field]:
                    raise ValueError(f"{name} has inconsistent episode and action {field}")
            episodes.append(precision_episode(action, coordinate, plan, name))
        if (shard["shard_result"]["total_episodes"] != len(recorded)
                or shard["shard_result"]["total_successes"]
                != sum(episode["success"] for episode in recorded.values())):
            raise ValueError(f"{name} has inconsistent shard outcome totals")
    summaries = []
    outcomes = {}
    for scale, rows in itertools.product(plan["quantization_scales"], plan["frequency_rows"]):
        group = [e for e in episodes
                 if (e["quantization_scale"], e["frequency_rows"]) == (scale, rows)]
        outcomes[(scale, rows)] = {(e["task_id"], e["episode_idx"]): e["success"] for e in group}
        if not group:
            continue
        summaries.append({
            "quantization_scale": scale, "frequency_rows": rows,
            "episodes": len(group), "planned_episodes": len(states) * len(plan["task_ids"]),
            "successes": sum(e["success"] for e in group),
            "policy_calls": sum(e["policy_calls"] for e in group),
            "payload_bits": sum(e["payload_bits"] for e in group),
            "mean_bits_per_episode": sum(e["payload_bits"] for e in group) / len(group),
            **{f"episode_mean_{key}": sum(e[f"mean_{key}"] for e in group) / len(group)
               for key in PRECISION_DIAGNOSTIC_FIELDS},
            "task_successes": {str(task): sum(e["success"] for e in group if e["task_id"] == task)
                               for task in sorted({e["task_id"] for e in group})},
        })
    comparisons = [((scale, 2), (scale, 8)) for scale in plan["quantization_scales"]]
    comparisons += [((scale, rows), (10.0, rows))
                    for scale in plan["quantization_scales"] if scale != 10.0
                    for rows in plan["frequency_rows"]]
    paired = []
    for candidate, reference in comparisons:
        left, right = outcomes[candidate], outcomes[reference]
        common = sorted(left.keys() & right.keys())
        paired.append({
            "candidate_scale": candidate[0], "candidate_rows": candidate[1],
            "reference_scale": reference[0], "reference_rows": reference[1],
            "complete_pairs": len(common),
            "wins": sum(left[key] and not right[key] for key in common),
            "losses": sum(right[key] and not left[key] for key in common),
            "unpaired_candidate_episodes": len(left) - len(common),
            "unpaired_reference_episodes": len(right) - len(common),
        })
    return {
        "schema": "openvla-oft-precision-prefix-analysis-v1",
        "protocol": plan["schema"], "suite": plan["suite"],
        "planned_episodes": plan["planned_episodes"], "completed_episodes": len(episodes),
        "complete": set(coordinates) == expected,
        "missing_coordinates": [
            {"task_id": task, "quantization_scale": scale, "frequency_rows": rows}
            for task, scale, rows in sorted(expected - set(coordinates))
        ],
        "failed_attempts": failed,
        "recovered_partial_episodes": sum(len(attempt["completed_episodes"]) for attempt in failed),
        "software_runtime": runtime_versions,
        "payload_elapsed_seconds": elapsed_seconds,
        "summaries": summaries, "paired_comparisons": paired, "episodes": episodes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frequency-shard", type=Path, action="append", default=[])
    parser.add_argument("--frequency-output", type=Path, default=None)
    parser.add_argument("--precision-shard", type=Path, action="append", default=[])
    parser.add_argument("--precision-protocol", type=Path)
    parser.add_argument("--second-seed-shard", type=Path, action="append", default=[])
    parser.add_argument("--second-seed-reference-shard", type=Path, action="append", default=[])
    parser.add_argument("--libero10-reference-shard", type=Path, action="append", default=[])
    parser.add_argument("--libero10-time-shard", type=Path, action="append", default=[])
    parser.add_argument("--extension-shard", type=Path, action="append", default=[])
    parser.add_argument("--reported-goal-result", type=Path)
    args = parser.parse_args()
    if args.extension_shard:
        result = aggregate_every_chunk_extensions(
            [(path.name, json.loads(path.read_text())) for path in args.extension_shard],
            args.reported_goal_result,
        )
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        return
    if args.second_seed_shard:
        def load(paths):
            return [(path.name, json.loads(path.read_text())) for path in paths]

        result = aggregate_second_seed(load(args.second_seed_shard), load(args.second_seed_reference_shard))
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        return
    if args.libero10_time_shard:
        result = aggregate_libero10_time_truncation(
            [(path.name, json.loads(path.read_text())) for path in args.libero10_reference_shard],
            [(path.name, json.loads(path.read_text())) for path in args.libero10_time_shard],
        )
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        return
    if args.precision_protocol is not None:
        if args.shard or args.frequency_shard or args.frequency_output:
            parser.error("Precision analysis requires its dedicated shard inputs")
        result = aggregate_precision_prefix(
            [(path.name, json.loads(path.read_text())) for path in args.precision_shard],
            json.loads(args.precision_protocol.read_text()),
        )
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        return
    if args.precision_shard or not args.shard:
        parser.error("Provide official --shard inputs or a precision protocol with its shards")
    named_shards = [(path.name, json.loads(path.read_text())) for path in args.shard]
    result = aggregate_official_scale(named_shards)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    if args.frequency_output is not None:
        frequency_shards = [
            (path.name, json.loads(path.read_text())) for path in args.frequency_shard
        ]
        frequency_result = aggregate_frequency_truncation(named_shards + frequency_shards)
        args.frequency_output.write_text(
            json.dumps(frequency_result, indent=2, sort_keys=True) + "\n"
        )


if __name__ == "__main__":
    main()
