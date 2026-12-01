#!/usr/bin/env python3
"""Run one task of the official openpi LIBERO client against a pi0.5 server, coding every call.

The episode loop is openpi's examples/libero/main.py at the pinned revision: seed 7, the environment
seeded per task, ten settling steps, 224-pixel padded inputs and five of the ten predicted
steps executed per call. With --frequency-rows, the five executed steps of every call pass the
temporal DCT codec of the OpenVLA-OFT runs, and the robot executes the decoded chunk as received.
"""

from __future__ import annotations

import argparse
import collections
import functools
import hashlib
import json
import math
import pathlib
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import websockets.sync.client
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from openpi_client import image_tools, websocket_client_policy

# The client runs in the Python 3.10 runtime of the OpenVLA-OFT runs, which does not install this package.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import fpe

sys.path.pop(0)

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 256
MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}
FREQUENCY_ROW_CHOICES = (2, 4, 5)
# The client runs on Python 3.10, which has no datetime.UTC.
UTC = timezone(timedelta(0))
# The server's event loop blocks while XLA compiles its first call, longer than the default
# 20-second keepalive on a loaded host, so the client holds the connection without pings.
websockets.sync.client.connect = functools.partial(
    websockets.sync.client.connect, ping_interval=None
)


def quaternion_axis_angle(quaternion: np.ndarray) -> np.ndarray:
    quaternion = np.array(quaternion, dtype=np.float64)
    quaternion[3] = min(1.0, max(-1.0, quaternion[3]))
    denominator = np.sqrt(1.0 - quaternion[3] * quaternion[3])
    if math.isclose(denominator, 0.0):
        return np.zeros(3)
    return quaternion[:3] * 2.0 * math.acos(quaternion[3]) / denominator


def coded_chunk(
    chunk: np.ndarray, rows: int, binding: str, scale: float
) -> tuple[np.ndarray, dict]:
    raw = np.asarray(chunk, dtype=np.float64)
    sent = fpe.transmit(raw, rows, binding=binding, scale=scale)
    payload = {
        "payload_bits": 8 * len(sent.message),
        "full_code_bits": sent.code.bits(sent.code.horizon),
        "quantized_coefficients": sent.code.quantized_coefficients.tolist(),
        "reconstruction_error_l2": float(np.linalg.norm(sent.chunk - raw)),
        "codec_encode_seconds": sent.encode_seconds,
        "codec_decode_seconds": sent.decode_seconds,
    }
    return sent.chunk, payload


def git_revision(path: pathlib.Path) -> str:
    return subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()


def run_shard(arguments: argparse.Namespace) -> None:
    output = pathlib.Path(arguments.output)
    output.mkdir(parents=True, exist_ok=False)
    np.random.seed(arguments.seed)
    task_suite = benchmark.get_benchmark_dict()[arguments.suite]()
    task = task_suite.get_task(arguments.task_id)
    initial_states = task_suite.get_task_init_states(arguments.task_id)
    bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(
        bddl_file_name=bddl,
        camera_heights=LIBERO_ENV_RESOLUTION,
        camera_widths=LIBERO_ENV_RESOLUTION,
    )
    env.seed(arguments.seed)
    client = websocket_client_policy.WebsocketClientPolicy(arguments.host, arguments.port)
    metadata = {
        "suite": arguments.suite,
        "task_id": arguments.task_id,
        "task_description": task.language,
        "seed": arguments.seed,
        "trials": arguments.trials,
        "replan_steps": arguments.replan_steps,
        "frequency_rows": arguments.frequency_rows,
        "quantization_scale": arguments.quantization_scale,
        "policy_config": "pi05_libero",
        "checkpoint": arguments.checkpoint,
        "server_metadata": client.get_server_metadata(),
        "openpi_revision": git_revision(pathlib.Path(arguments.openpi_source)),
        "libero_revision": git_revision(pathlib.Path(arguments.libero_source)),
        "launcher_revision": arguments.launcher_revision,
        "start_utc": datetime.now(UTC).isoformat(),
    }
    (output / "run_metadata.json").write_text(json.dumps(metadata, indent=2, default=str) + "\n")
    records = []
    for episode in range(arguments.trials):
        env.reset()
        obs = env.set_init_state(initial_states[episode])
        plan: collections.deque = collections.deque()
        record = {
            "task_id": arguments.task_id,
            "episode_idx": episode,
            "policy_seconds": [],
            "server_infer_ms": [],
            "executed_chunks": [],
            "payloads": [],
        }
        t, done, error = 0, False, None
        started = time.time()
        while t < MAX_STEPS[arguments.suite] + arguments.num_steps_wait:
            if t < arguments.num_steps_wait:
                obs, _, done, _ = env.step(LIBERO_DUMMY_ACTION)
                t += 1
                continue
            if not plan:
                image = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                size = arguments.resize_size
                element = {
                    "observation/image": image_tools.convert_to_uint8(
                        image_tools.resize_with_pad(image, size, size)
                    ),
                    "observation/wrist_image": image_tools.convert_to_uint8(
                        image_tools.resize_with_pad(wrist, size, size)
                    ),
                    "observation/state": np.concatenate(
                        (
                            obs["robot0_eef_pos"],
                            quaternion_axis_angle(obs["robot0_eef_quat"]),
                            obs["robot0_gripper_qpos"],
                        )
                    ),
                    "prompt": str(task.language),
                }
                call_started = time.perf_counter()
                response = client.infer(element)
                record["policy_seconds"].append(time.perf_counter() - call_started)
                record["server_infer_ms"].append(response["server_timing"]["infer_ms"])
                chunk = np.asarray(response["actions"][: arguments.replan_steps], dtype=np.float64)
                if arguments.frequency_rows is not None:
                    binding = hashlib.sha256(
                        json.dumps(
                            [
                                arguments.suite,
                                arguments.task_id,
                                episode,
                                len(record["payloads"]),
                                arguments.seed,
                            ]
                        ).encode()
                    ).hexdigest()
                    chunk, payload = coded_chunk(
                        chunk, arguments.frequency_rows, binding, arguments.quantization_scale
                    )
                    record["payloads"].append(payload)
                record["executed_chunks"].append(chunk.tolist())
                plan.extend(chunk)
            try:
                obs, _, done, _ = env.step(plan.popleft().tolist())
            except Exception as exception:  # the official client ends the episode as a failure
                error = repr(exception)
                break
            if done:
                break
            t += 1
        record.update(
            {
                "success": bool(done),
                "steps": t,
                "action_call_count": len(record["executed_chunks"]),
                "simulation_seconds": time.time() - started,
                "environment_error": error,
                "payload_bits_per_call": [
                    payload["payload_bits"] for payload in record["payloads"]
                ],
            }
        )
        records.append(record)
        with (output / "episodes.jsonl").open("a") as handle:
            handle.write(json.dumps(record) + "\n")
    metadata["end_utc"] = datetime.now(UTC).isoformat()
    (output / "run_metadata.json").write_text(json.dumps(metadata, indent=2, default=str) + "\n")
    summary = {
        "suite": arguments.suite,
        "task_id": arguments.task_id,
        "frequency_rows": arguments.frequency_rows,
        "seed": arguments.seed,
        "episodes": len(records),
        "successes": sum(record["success"] for record in records),
        "environment_errors": sum(record["environment_error"] is not None for record in records),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=sorted(MAX_STEPS), required=True)
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--resize-size", type=int, default=224)
    parser.add_argument("--replan-steps", type=int, default=5)
    parser.add_argument("--num-steps-wait", type=int, default=10)
    parser.add_argument("--frequency-rows", type=int, choices=FREQUENCY_ROW_CHOICES)
    parser.add_argument("--quantization-scale", type=float, default=10.0)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--openpi-source", required=True)
    parser.add_argument("--libero-source", required=True)
    parser.add_argument("--launcher-revision", required=True)
    parser.add_argument("--output", required=True)
    run_shard(parser.parse_args())


if __name__ == "__main__":
    main()
