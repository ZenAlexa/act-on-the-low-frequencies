#!/usr/bin/env python3
"""Aggregate the pi0.5 every-chunk shards under the registered operating-point rule.

`--compact RUNS` first writes one compact shard per finished run directory into `--shard-dir`
(episode outcomes, call counts, per-call bits and times). `--seed 8` reads the replicate, and `--pooled-with SEED7_SHARDS` adds the registered test
over the 20 task-seed units of both seeds.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import analyze_openvla_oft_official_scale as official
import analyze_task_energy_success as energy_rank

SCHEMA = "dsat-pi05-every-chunk-shard-v1"
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
ARMS = ("native", "freq5", "freq2", "freq4")
CODED_ROWS = {"freq5": 5, "freq2": 2, "freq4": 4}
LEVELS = (1, 2, 4, 5)
HEADER_BITS, SEGMENT_BITS, ROW_INDEX_BITS, AXES, COEFFICIENT_BITS = 400, 88, 16, 7, 8
ARM_AXES = 6


def fixed_length_bits(rows: int) -> int:
    """Bits of the codec stream with every coefficient at one byte: header, band fields and rows."""
    levels = LEVELS.index(rows) + 1
    return HEADER_BITS + levels * SEGMENT_BITS + rows * (ROW_INDEX_BITS + AXES * COEFFICIENT_BITS)


def compact(runs: Path, shard_dir: Path) -> None:
    shard_dir.mkdir(parents=True, exist_ok=True)
    for exit_file in sorted(runs.glob("*.exit")):
        status = exit_file.read_text().split()
        run = exit_file.with_suffix("")
        if status[0] != "0" or not (run / "summary.json").exists():
            raise ValueError(f"{run.name} did not finish: {' '.join(status)}")
        metadata = json.loads((run / "run_metadata.json").read_text())
        episodes = []
        for line in (run / "episodes.jsonl").read_text().splitlines():
            record = json.loads(line)
            payloads = record["payloads"]
            episodes.append(
                {
                    "task_id": record["task_id"],
                    "episode_idx": record["episode_idx"],
                    "success": record["success"],
                    "steps": record["steps"],
                    "action_call_count": record["action_call_count"],
                    "environment_error": record["environment_error"],
                    "simulation_seconds": record["simulation_seconds"],
                    "policy_ms_per_call": [
                        round(1000 * value, 1) for value in record["policy_seconds"]
                    ],
                    "server_infer_ms_per_call": [
                        round(value, 1) for value in record["server_infer_ms"]
                    ],
                    "payload_bits_per_call": record["payload_bits_per_call"],
                    "codec_us_per_call": [
                        round(
                            1e6
                            * (payload["codec_encode_seconds"] + payload["codec_decode_seconds"])
                        )
                        for payload in payloads
                    ],
                    "reconstruction_error_l2_per_call": [
                        round(payload["reconstruction_error_l2"], 4) for payload in payloads
                    ],
                }
            )
        squared = [
            [
                sum(
                    float(payload["quantized_coefficients"][frequency][axis]) ** 2
                    for line in (run / "episodes.jsonl").read_text().splitlines()
                    for payload in json.loads(line)["payloads"]
                )
                for axis in range(AXES)
            ]
            for frequency in range(5)
        ]
        shard = {
            "schema": SCHEMA,
            "run": run.name,
            "exit": " ".join(status),
            "metadata": {key: value for key, value in metadata.items() if key != "server_metadata"},
            "episode_results": episodes,
            "quantized_energy_by_frequency_axis": squared
            if metadata["frequency_rows"] == 5
            else None,
        }
        (shard_dir / f"{run.name}.json").write_text(json.dumps(shard) + "\n")


def load_episodes(shard_dir: Path, seed: int = 7) -> dict:
    episodes: dict = {}
    for path in sorted(shard_dir.glob("*.json")):
        shard = json.loads(path.read_text())
        suite, task, arm = shard["run"].rsplit("-", 2)
        task_id = int(task.removeprefix("task"))
        rows = shard["metadata"]["frequency_rows"]
        if rows != CODED_ROWS.get(arm) or shard["metadata"]["seed"] != seed:
            raise ValueError(
                f"{path.name} records rows {rows} and seed {shard['metadata']['seed']}"
            )
        records = {episode["episode_idx"]: episode for episode in shard["episode_results"]}
        if sorted(records) != list(range(50)):
            raise ValueError(f"{path.name} holds {len(records)} of the 50 official initial states")
        episodes[(suite, arm, task_id)] = records
    return episodes


def arm_summary(episodes: dict, suite: str, arm: str) -> dict:
    records = [record for task in range(10) for record in episodes[(suite, arm, task)].values()]
    calls = sum(record["action_call_count"] for record in records)
    infer = [value for record in records for value in record["server_infer_ms_per_call"]]
    summary = {
        "episodes": len(records),
        "successes": sum(record["success"] for record in records),
        "success_rate_percent": 100.0 * sum(record["success"] for record in records) / len(records),
        "calls": calls,
        "environment_errors": sum(record["environment_error"] is not None for record in records),
        "server_infer_ms_median": statistics.median(infer),
    }
    if arm in CODED_ROWS:
        bits = [value for record in records for value in record["payload_bits_per_call"]]
        codec = [value for record in records for value in record["codec_us_per_call"]]
        summary.update(
            {
                "fixed_length_bits_per_call": fixed_length_bits(CODED_ROWS[arm]),
                "stream_bits_per_call_mean": sum(bits) / len(bits),
                "codec_ms_median": statistics.median(codec) / 1000.0,
            }
        )
    return summary


def energy_success_association(shard_dir: Path, suites: dict) -> dict:
    """Rank association of the energy two rows drop with the task-level success change, 40 tasks."""
    dropped, changes = [], []
    for suite in SUITES:
        differences = suites[suite]["contrasts"]["freq2_vs_freq5"][
            "task_success_differences_points"
        ]
        for task in range(10):
            shard = json.loads((shard_dir / f"{suite}-task{task}-freq5.json").read_text())
            energy = shard["quantized_energy_by_frequency_axis"]
            total = sum(
                energy[frequency][axis] for frequency in range(5) for axis in range(ARM_AXES)
            )
            tail = sum(
                energy[frequency][axis] for frequency in range(2, 5) for axis in range(ARM_AXES)
            )
            dropped.append(100 * tail / total)
            changes.append(differences[task])
    observed = energy_rank.pearson(energy_rank.ranks(dropped), energy_rank.ranks(changes))
    generator = energy_rank.random.Random(energy_rank.SEED + 2)
    shuffled, extreme, rank_dropped = list(changes), 0, energy_rank.ranks(dropped)
    for _ in range(energy_rank.PERMUTATIONS):
        generator.shuffle(shuffled)
        extreme += (
            abs(energy_rank.pearson(rank_dropped, energy_rank.ranks(shuffled)))
            >= abs(observed) - 1e-12
        )
    return {
        "tasks": len(dropped),
        "rows": 2,
        "spearman": observed,
        "permutation_p_two_sided": extreme / energy_rank.PERMUTATIONS,
        "dropped_share_percent_range": [min(dropped), max(dropped)],
    }


def aggregate(shard_dir: Path, seed: int = 7) -> dict:
    episodes = load_episodes(shard_dir, seed)
    suites = {}
    for suite in SUITES:
        contrasts = {
            f"{arm}_vs_freq5": official.frequency_contrast(episodes, suite, arm, "freq5")
            for arm in ("freq2", "freq4", "native")
        }
        contrasts["freq2_vs_native"] = official.frequency_contrast(
            episodes, suite, "freq2", "native"
        )
        operating_point = next(
            (arm for arm in ("freq2", "freq4") if contrasts[f"{arm}_vs_freq5"]["non_inferior"]),
            None,
        )
        suites[suite] = {
            "arms": {arm: arm_summary(episodes, suite, arm) for arm in ARMS},
            "contrasts": contrasts,
            "operating_point": operating_point,
            "prefix_keeps_success": operating_point is not None,
        }
    return {
        "schema": "dsat-pi05-every-chunk-v1",
        "protocol": "pi05-every-chunk-protocol.json"
        if seed == 7
        else f"pi05-every-chunk-seed{seed}-protocol.json",
        "seed": seed,
        "registered_test": {
            "tolerance_points": official.NON_INFERIORITY_TOLERANCE_POINTS,
            "level": official.NON_INFERIORITY_LEVEL,
            "unit": "task, 10 per suite",
            "reference": "freq5, the quantized full code",
        },
        "suites": suites,
        "suites_kept": [suite for suite in SUITES if suites[suite]["prefix_keeps_success"]],
        "energy_success": energy_success_association(shard_dir, suites),
        "quantized_energy_share_by_row_percent": energy_share_by_row(shard_dir),
    }


def energy_share_by_row(shard_dir: Path) -> list[float]:
    """Share of the quantized six-axis arm energy in each of the five rows over every freq5 call."""
    totals = [0.0] * 5
    for path in sorted(shard_dir.glob("*-freq5.json")):
        energy = json.loads(path.read_text())["quantized_energy_by_frequency_axis"]
        for frequency in range(5):
            totals[frequency] += sum(energy[frequency][axis] for axis in range(ARM_AXES))
    return [100 * value / sum(totals) for value in totals]


def pooled_with(result: dict, first: dict) -> dict:
    """The registered test over both seeds' task-seed units, and the first seed's replication."""
    suites = {}
    for suite in SUITES:
        contrasts = {}
        for arm in ("freq2", "freq4", "native"):
            units = [
                difference
                for run in (first, result)
                for difference in run["suites"][suite]["contrasts"][f"{arm}_vs_freq5"][
                    "task_success_differences_points"
                ]
            ]
            wins = sum(
                run["suites"][suite]["contrasts"][f"{arm}_vs_freq5"]["arm_wins"]
                for run in (first, result)
            )
            losses = sum(
                run["suites"][suite]["contrasts"][f"{arm}_vs_freq5"]["arm_losses"]
                for run in (first, result)
            )
            p_value = official.one_sided_sign_flip_p_value(
                units, official.NON_INFERIORITY_TOLERANCE_POINTS
            )
            contrasts[f"{arm}_vs_freq5"] = {
                "task_seed_units": len(units),
                "success_delta_points": sum(units) / len(units),
                "arm_wins": wins,
                "arm_losses": losses,
                "exact_sign_test_p_value": official.exact_sign_test_p_value(wins, losses),
                "non_inferiority_p_value": p_value,
                "non_inferior": p_value <= official.NON_INFERIORITY_LEVEL,
            }
        operating_point = next(
            (arm for arm in ("freq2", "freq4") if contrasts[f"{arm}_vs_freq5"]["non_inferior"]),
            None,
        )
        first_point = first["suites"][suite]["operating_point"]
        suites[suite] = {
            "contrasts": contrasts,
            "operating_point": operating_point,
            "prefix_keeps_success": operating_point is not None,
            "first_seed_operating_point": first_point,
            "replicates": first_point is not None
            and result["suites"][suite]["contrasts"][f"{first_point}_vs_freq5"]["non_inferior"],
        }
    return {
        "seeds": [first.get("seed", 7), result["seed"]],
        "suites": suites,
        "suites_kept": [suite for suite in SUITES if suites[suite]["prefix_keeps_success"]],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compact", type=Path, help="directory of finished runs to compact first")
    parser.add_argument("--shard-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--pooled-with", type=Path, help="shard directory of the first seed")
    arguments = parser.parse_args()
    if arguments.compact is not None:
        compact(arguments.compact, arguments.shard_dir)
    result = aggregate(arguments.shard_dir, arguments.seed)
    if arguments.pooled_with is not None:
        result["pooled"] = pooled_with(result, aggregate(arguments.pooled_with))
    arguments.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
