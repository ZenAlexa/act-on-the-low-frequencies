#!/usr/bin/env python3
"""Wrap OpenVLA-OFT task runs into shard records and a paired aggregate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

SHARD_SCHEMA = "dsat-openvla-oft-libero-cluster-shard-v1"
AGGREGATE_SCHEMA = "libero-openvla-oft-independent-task-paired-aggregate/v1"
OFFICIAL_EPISODES = 50
GENERATED_CHUNK_LENGTH = 8
MODE_LABEL = {None: "depth8", 8: "depth8", 4: "prefix-depth4"}
FREQUENCY_MODE_LABEL = {8: "quantized-full", 1: "freq1", 2: "freq2", 4: "freq4"}
EXECUTION_SEMANTICS = {
    "depth8": "full-chunk",
    "prefix-depth4": "prefix-depth",
    "quantized-full": "full-chunk",
    "freq2": "full-chunk",
    "freq4": "full-chunk",
    "freq1": "full-chunk",
    "time2": "full-chunk",
    "time4": "full-chunk",
    "uniform2": "full-chunk",
    "uniform4": "full-chunk",
}


def read_run(directory: Path) -> dict:
    metadata = json.loads((directory / "run_metadata.json").read_text())
    episodes = json.loads((directory / "episode_results.json").read_text())
    for episode in episodes:
        actions = directory / "episode_actions" / f"episode-{episode['episode_idx']:03d}.json"
        if actions.exists():
            payloads = json.loads(actions.read_text()).get("spectral_payloads", [])
            episode["codec_seconds_per_call"] = [
                payload["codec_encode_seconds"] + payload["codec_decode_seconds"]
                for payload in payloads
                if "codec_encode_seconds" in payload
            ]
    return {"directory": directory, "metadata": metadata, "episodes": episodes}


def run_mode(launcher_arguments: dict) -> str:
    if launcher_arguments.get("uniform_bits") is not None:
        return f"uniform{launcher_arguments['uniform_bits']}"
    if launcher_arguments.get("time_samples") is not None:
        return f"time{launcher_arguments['time_samples']}"
    frequency_rows = launcher_arguments.get("frequency_rows")
    if frequency_rows is not None:
        return FREQUENCY_MODE_LABEL[frequency_rows]
    return MODE_LABEL[launcher_arguments.get("open_loop_steps")]


def run_key(run: dict) -> tuple[str, int, str]:
    metadata = run["metadata"]
    return metadata["suite"], metadata["task_id"], run_mode(metadata["launcher_arguments"])


def merge_runs(runs: list[dict]) -> dict:
    ordered = sorted(runs, key=lambda run: run["metadata"].get("start_episode", 0))
    episodes: dict[int, dict] = {}
    for run in ordered:
        for episode in run["episodes"]:
            index = episode["episode_idx"]
            if index in episodes:
                raise ValueError(f"episode {index} appears in two runs for {run_key(run)}")
            episodes[index] = episode
    # A run covers a leading block of the official initial states; a full shard covers all 50.
    if not episodes or sorted(episodes) != list(range(len(episodes))):
        raise ValueError(f"{run_key(ordered[0])} covers episodes {sorted(episodes)}, not 0 onward")
    revisions = {run["metadata"]["checkpoint_revision"] for run in ordered}
    seeds = {run["metadata"]["seed"] for run in ordered}
    if len(revisions) != 1 or len(seeds) != 1:
        raise ValueError(f"{run_key(ordered[0])} mixes checkpoint revisions or seeds")
    return {
        "key": run_key(ordered[0]),
        "runs": ordered,
        "episodes": [episodes[index] for index in sorted(episodes)],
    }


def shard_record(merged: dict) -> dict:
    suite, task_id, mode = merged["key"]
    head = merged["runs"][0]["metadata"]
    open_loop_steps = head["launcher_arguments"].get("open_loop_steps")
    frequency_rows = head["launcher_arguments"].get("frequency_rows")
    frequency_fields = (
        "frequency_rows",
        "time_samples",
        "uniform_bits",
        "payload_bits",
        "payload_bits_per_call",
        "policy_seconds_per_call",
        "codec_seconds_per_call",
    )
    episodes = [
        {
            "task_id": episode["task_id"],
            "episode_idx": episode["episode_idx"],
            "success": bool(episode["success"]),
            "goal_fraction": episode.get("goal_fraction"),
            "open_loop_steps": episode.get("open_loop_steps"),
            "simulation_seconds": episode.get("simulation_seconds"),
            "video_seconds": episode.get("video_seconds"),
            "action_call_count": episode["action_call_count"],
            "environment_step_count": episode["environment_step_count"],
            **{field: episode[field] for field in frequency_fields if field in episode},
        }
        for episode in merged["episodes"]
    ]
    successes = sum(episode["success"] for episode in episodes)
    return {
        "schema": SHARD_SCHEMA,
        "protocol": {
            "suite": suite,
            "task_id": task_id,
            "task_description": head["task_description"],
            "trials": len(episodes),
            "start_episode": 0,
            "seed": head["seed"],
            "environment_seed": head["launcher_arguments"].get("environment_seed", 0),
            "open_loop_steps": open_loop_steps,
            "frequency_rows": frequency_rows,
            "time_samples": head["launcher_arguments"].get("time_samples"),
            "uniform_bits": head["launcher_arguments"].get("uniform_bits"),
            "checkpoint_revision": head["checkpoint_revision"],
            "openvla_oft_revision": head["sources"]["openvla_oft"],
            "libero_revision": head["sources"]["libero"],
            "renderer": "osmesa",
            "generated_action_chunk_length": GENERATED_CHUNK_LENGTH,
        },
        "runtime": {
            "host": "an H200 server",
            "packages": head.get("packages", {}),
            "run_directories": [
                {
                    "path": str(run["directory"]),
                    "start_episode": run["metadata"].get("start_episode", 0),
                    "episode_count": len(run["episodes"]),
                    "launcher_revision": run["metadata"]["launcher_revision"],
                    "start_utc": run["metadata"]["start_utc"],
                    "end_utc": run["metadata"]["end_utc"],
                }
                for run in merged["runs"]
            ],
        },
        "shard_result": {
            "run_id": f"{suite}-task{task_id}-{mode}",
            "total_episodes": len(episodes),
            "total_successes": successes,
            "success_rate": successes / len(episodes),
        },
        "episode_results": episodes,
    }


def aggregate_run_row(merged: dict, shard: dict) -> dict:
    suite, task_id, mode = merged["key"]
    episodes = shard["episode_results"]
    successes = shard["shard_result"]["total_successes"]
    depth = 4 if mode == "prefix-depth4" else GENERATED_CHUNK_LENGTH
    totals = {
        field: sum(episode[field] or 0 for episode in episodes)
        for field in (
            "simulation_seconds",
            "video_seconds",
            "action_call_count",
            "environment_step_count",
        )
    }
    return {
        "suite": suite,
        "task_id": task_id,
        "task_description": shard["protocol"]["task_description"],
        "execution_depth": depth,
        "execution_semantics": EXECUTION_SEMANTICS[mode],
        "run_directories": shard["runtime"]["run_directories"],
        "episodes_requested": OFFICIAL_EPISODES,
        "episodes_completed": len(episodes),
        "initial_state_range": [0, OFFICIAL_EPISODES - 1],
        "successes": successes,
        "failure_indices": [
            episode["episode_idx"] for episode in episodes if not episode["success"]
        ],
        "success_rate": successes / len(episodes),
        "success_rate_completed": successes / len(episodes),
        "completion_fraction": 1.0,
        "costs": {
            field: {"total": total, "mean": total / len(episodes)}
            for field, total in totals.items()
        },
        "checkpoint_revision": shard["protocol"]["checkpoint_revision"],
        "openvla_oft_revision": shard["protocol"]["openvla_oft_revision"],
        "libero_revision": shard["protocol"]["libero_revision"],
        "actual_terminal_state": "complete",
        "raw_results_status": "remote-preserved",
    }


def aggregate_record(name: str, merged_runs: list[dict], shards: list[dict]) -> dict:
    head = shards[0]["protocol"]
    return {
        "schema": AGGREGATE_SCHEMA,
        "evaluation": {
            "name": name,
            "seed": head["seed"],
            "episodes_per_task": OFFICIAL_EPISODES,
            "initial_states": "official-default-indexed-states-0-49",
            "task_pair": [
                {
                    "suite": shard["protocol"]["suite"],
                    "task_id": shard["protocol"]["task_id"],
                    "task_description": shard["protocol"]["task_description"],
                }
                for shard in shards
                if shard["protocol"]["open_loop_steps"] in (None, GENERATED_CHUNK_LENGTH)
                and shard["protocol"]["frequency_rows"] is None
            ],
            "execution_depths": [GENERATED_CHUNK_LENGTH, 4],
            "execution_semantics": {"depth8": "full-chunk", "depth4": "prefix-depth"},
            "generated_action_chunk_length": GENERATED_CHUNK_LENGTH,
            "renderer": "osmesa",
            "openvla_oft_revision": head["openvla_oft_revision"],
            "libero_revision": head["libero_revision"],
            "raw_results": "remote",
            "videos": "remote",
            "local_payload": "aggregate-only",
        },
        "runs": [
            aggregate_run_row(merged, shard)
            for merged, shard in zip(merged_runs, shards, strict=True)
        ],
    }


def wrap(run_directories: list[Path]) -> tuple[list[dict], list[dict]]:
    grouped: dict[tuple[str, int, str], list[dict]] = {}
    for directory in run_directories:
        run = read_run(directory)
        grouped.setdefault(run_key(run), []).append(run)
    merged_runs = [merge_runs(grouped[key]) for key in sorted(grouped)]
    shards = [shard_record(merged) for merged in merged_runs]
    return merged_runs, shards


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, action="append", required=True)
    parser.add_argument("--shard-dir", type=Path, default=None)
    parser.add_argument("--aggregate", type=Path, default=None)
    parser.add_argument("--aggregate-name", default="official-openvla-oft-libero-h200-osmesa")
    args = parser.parse_args()
    merged_runs, shards = wrap(args.run)
    if args.shard_dir is not None:
        args.shard_dir.mkdir(parents=True, exist_ok=True)
        for shard in shards:
            path = args.shard_dir / f"{shard['shard_result']['run_id']}.json"
            path.write_text(json.dumps(shard, indent=2, sort_keys=True) + "\n")
    if args.aggregate is not None:
        record = aggregate_record(args.aggregate_name, merged_runs, shards)
        args.aggregate.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
