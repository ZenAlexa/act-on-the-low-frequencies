import argparse
import dataclasses
import hashlib
import importlib.machinery
import json
import os
import shutil
import subprocess
import sys
import time
import types
from datetime import datetime, timedelta, timezone
from importlib import metadata
from pathlib import Path

import numpy as np

# The upstream runtime runs Python 3.10 without this package installed: import fpe from this checkout and
# leave sys.path, so that the checkout's experiments/ never joins OpenVLA-OFT's experiments namespace.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fpe

sys.path.pop(0)

UTC = timezone(timedelta(0))
FREQUENCY_ROW_CHOICES = (1, 2, 4, 8)
TIME_SAMPLE_CHOICES = (1, 2, 4)
SPECTRAL_QUANTIZATION_SCALE = 10.0
ARM_AXES = 6


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--oft-source", required=True)
    parser.add_argument("--libero-source", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--checkpoint-revision", required=True)
    parser.add_argument("--suite", required=True)
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument(
        "--trials",
        type=int,
        default=50,
        help="Total official initial-state count; the exclusive index endpoint is trials",
    )
    parser.add_argument(
        "--start-episode",
        type=int,
        default=0,
        help="Inclusive official initial-state index for this process",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--environment-seed",
        type=int,
        default=0,
        help="Seed of the LIBERO environment; the official runner fixes it at 0",
    )
    parser.add_argument("--open-loop-steps", type=int, default=None)
    parser.add_argument("--open-loop-plan", default=None)
    parser.add_argument(
        "--frequency-rows",
        type=int,
        choices=FREQUENCY_ROW_CHOICES,
        default=None,
        help="Pass every chunk through the temporal DCT codec and keep the lowest rows",
    )
    parser.add_argument(
        "--time-samples",
        type=int,
        choices=TIME_SAMPLE_CHOICES,
        default=None,
        help="Send evenly spaced steps of every chunk as their own code and interpolate linearly",
    )
    parser.add_argument(
        "--uniform-bits",
        type=int,
        default=None,
        help="Send every step as OpenVLA-style uniform bins over the checkpoint's [q01, q99] range",
    )
    parser.add_argument("--quantization-scale", type=float, default=SPECTRAL_QUANTIZATION_SCALE)
    parser.add_argument("--preserve-quantized-gripper", action="store_true")
    parser.add_argument(
        "--repeat-initial-state",
        type=int,
        default=None,
        help="Start every episode at this official initial state; episode e uses continuation seed e",
    )
    parser.add_argument(
        "--sampling-noise",
        type=float,
        default=None,
        help=(
            "Gaussian policy: add noise to the six arm axes of every predicted chunk, its scale a "
            "fraction of the checkpoint's [q01, q99] half-range"
        ),
    )
    parser.add_argument(
        "--decision-candidate",
        type=int,
        default=None,
        help=(
            "With --repeat-initial-state and --sampling-noise: the first chunk of every episode is "
            "this candidate's noise draw, coded by the chosen arm; later chunks are uncoded and "
            "draw their noise from the continuation seed"
        ),
    )
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--local-log-dir", required=True)
    parser.add_argument("--run-note", required=True)
    parser.add_argument("--launcher-revision", required=True)
    return parser.parse_args()


class InitialStateOffsetTaskSuite:
    def __init__(self, task_suite, start_episode: int):
        self.task_suite = task_suite
        self.start_episode = start_episode

    def get_task(self, task_id: int):
        return self.task_suite.get_task(task_id)

    def get_task_init_states(self, task_id: int):
        return self.task_suite.get_task_init_states(task_id)[self.start_episode :]


class RepeatedInitialStateTaskSuite(InitialStateOffsetTaskSuite):
    """Every episode starts at one official initial state; the episode index is the seed."""

    def __init__(self, task_suite, initial_state_index: int, start_episode: int, trials: int):
        super().__init__(task_suite, start_episode)
        self.initial_state_index = initial_state_index
        self.trials = trials

    def get_task_init_states(self, task_id: int):
        state = self.task_suite.get_task_init_states(task_id)[self.initial_state_index]
        return [state] * (self.trials - self.start_episode)


def noise_stream(suite: str, task_id: int, initial_state: int, *key: int) -> np.random.Generator:
    suite_key = int(hashlib.sha256(suite.encode()).hexdigest()[:8], 16)
    return np.random.default_rng([suite_key, task_id, initial_state, *key])


def seed_digest(suite: str, task_id: int, initial_state: int, seed: int) -> str:
    return hashlib.sha256(json.dumps([suite, task_id, initial_state, seed]).encode()).hexdigest()


def state_as_list(state) -> list:
    if hasattr(state, "detach"):
        state = state.detach().cpu().numpy()
    return np.asarray(state).tolist()


def frequency_truncated_chunk(
    action_chunk: list,
    frequency_rows: int,
    candidate_binding: str,
    preserve_quantized_gripper: bool = False,
    quantization_scale: float = SPECTRAL_QUANTIZATION_SCALE,
) -> tuple[list, dict]:
    if not np.isfinite(quantization_scale) or quantization_scale <= 0:
        raise ValueError("Quantization scale must be finite and positive")
    raw_chunk = np.stack([np.asarray(item, dtype=np.float64) for item in action_chunk])
    sent = fpe.transmit(
        raw_chunk,
        frequency_rows,
        binding=candidate_binding,
        scale=quantization_scale,
        discrete_gripper=preserve_quantized_gripper,
    )
    if preserve_quantized_gripper:
        payload = {
            "codec": "continuous-dct2-discrete-gripper-v1",
            "continuous_residual_tail_l2_upper": sent.residual_upper,
            "gripper_symbol_bits": 2,
            "stream_hex": sent.message.hex(),
        }
    else:
        payload = {"residual_tail_l2_upper": sent.residual_upper}
    payload.update(
        {
            "frequency_rows": frequency_rows,
            "revealed_frequencies": list(range(frequency_rows)),
            "payload_bits": 8 * len(sent.message),
            "full_code_bits": sent.code.bits(sent.code.horizon),
            "quantized_coefficients": sent.code.quantized_coefficients.tolist(),
            "quantization_scale": quantization_scale,
            "quantization_error_l2": float(np.linalg.norm(sent.code.quantized_full_chunk - raw_chunk)),
            "reconstruction_error_l2": float(np.linalg.norm(sent.chunk - raw_chunk)),
            "codec_encode_seconds": sent.encode_seconds,
            "codec_decode_seconds": sent.decode_seconds,
        }
    )
    dtype = np.asarray(action_chunk[0]).dtype
    return [np.asarray(row, dtype=dtype) for row in sent.chunk], payload


def time_sampled_chunk(
    action_chunk: list,
    time_samples: int,
    candidate_binding: str,
    quantization_scale: float = SPECTRAL_QUANTIZATION_SCALE,
) -> tuple[list, dict]:
    raw_chunk = np.stack([np.asarray(item, dtype=np.float64) for item in action_chunk])
    steps = np.arange(len(raw_chunk))
    indices = np.round(np.linspace(0, len(raw_chunk) - 1, time_samples)).astype(int)
    encoding_started = time.perf_counter()
    code = fpe.encode(raw_chunk[indices], binding=candidate_binding, scale=quantization_scale)
    stream = code.message(code.horizon)
    encoding_seconds = time.perf_counter() - encoding_started
    decoding_started = time.perf_counter()
    samples = fpe.decode(stream, binding=candidate_binding).chunk
    chunk = np.stack(
        [np.interp(steps, indices, samples[:, axis]) for axis in range(samples.shape[1])], axis=1
    )
    decoding_seconds = time.perf_counter() - decoding_started
    payload = {
        "time_samples": time_samples,
        "sample_indices": indices.tolist(),
        "payload_bits": 8 * len(stream),
        "quantized_coefficients": code.quantized_coefficients.tolist(),
        "quantization_scale": quantization_scale,
        "reconstruction_error_l2": float(np.linalg.norm(chunk - raw_chunk)),
        "codec_encode_seconds": encoding_seconds,
        "codec_decode_seconds": decoding_seconds,
    }
    dtype = np.asarray(action_chunk[0]).dtype
    return [np.asarray(row, dtype=dtype) for row in chunk], payload


def uniform_binned_chunk(action_chunk: list, bits: int, low, high) -> tuple[list, dict]:
    # Both ends read the bin edges from the checkpoint, so the message carries no header.
    raw_chunk = np.stack([np.asarray(item, dtype=np.float64) for item in action_chunk])
    low, high = np.asarray(low, dtype=np.float64), np.asarray(high, dtype=np.float64)
    levels = 2**bits
    width = (high - low) / levels
    indices = np.clip(np.floor((raw_chunk - low) / width), 0, levels - 1)
    chunk = low + (indices + 0.5) * width
    payload = {
        "uniform_bits": bits,
        "bin_low": low.tolist(),
        "bin_high": high.tolist(),
        "payload_bits": bits * raw_chunk.size,
        "bin_indices": indices.astype(int).tolist(),
        "reconstruction_error_l2": float(np.linalg.norm(chunk - raw_chunk)),
    }
    dtype = np.asarray(action_chunk[0]).dtype
    return [np.asarray(row, dtype=dtype) for row in chunk], payload


def source_revision(path: str) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", path, "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unavailable"


def package_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "unavailable"


def final_goal_fraction(environment) -> float | None:
    task_environment = getattr(environment, "env", None)
    parsed_problem = getattr(task_environment, "parsed_problem", None)
    predicate = getattr(task_environment, "_eval_predicate", None)
    if not isinstance(parsed_problem, dict) or not callable(predicate):
        return None
    goal_state = parsed_problem.get("goal_state")
    if not goal_state:
        return None
    return sum(bool(predicate(goal)) for goal in goal_state) / len(goal_state)


def checkpoint_view(source: str, destination: Path) -> Path:
    if destination.exists():
        return destination
    temporary_destination = destination.with_name(f"{destination.name}.tmp-{os.getpid()}")
    temporary_destination.mkdir(parents=True, exist_ok=False)
    weight_suffixes = {".bin", ".pt", ".pth", ".safetensors"}
    for source_path in Path(source).rglob("*"):
        relative_path = source_path.relative_to(source)
        destination_path = temporary_destination / relative_path
        if source_path.is_dir():
            destination_path.mkdir(parents=True, exist_ok=True)
            continue
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        if source_path.suffix in weight_suffixes:
            destination_path.symlink_to(source_path.resolve())
        else:
            shutil.copy2(source_path, destination_path)
    temporary_destination.rename(destination)
    return destination


def write_run_metadata(
    arguments,
    cfg,
    task_description,
    initial_states,
    output_dir: Path,
    checkpoint_path: Path,
    start_utc: str,
    end_utc: str | None,
    episode_results_path: Path,
    completed_initial_state_indices: list[int],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_payload = {
        "suite": arguments.suite,
        "task_id": arguments.task_id,
        "task_description": task_description,
        "seed": arguments.seed,
        "trials": arguments.trials,
        "start_episode": arguments.start_episode,
        "trial_range_semantics": (
            "trials is the exclusive endpoint of the official initial-state index range"
        ),
        "requested_initial_state_indices": (
            list(range(arguments.start_episode, arguments.trials))
            if arguments.repeat_initial_state is None
            else [arguments.repeat_initial_state]
        ),
        "continuation_seeds": (
            None
            if arguments.repeat_initial_state is None
            else list(range(arguments.start_episode, arguments.trials))
        ),
        "completed_initial_state_indices": completed_initial_state_indices,
        "restart_semantics": {
            "mode": "fresh-process-from-start-episode",
            "seed_reinitialized": arguments.seed,
            "initial_state_continuity": "official indexed initial states",
            "process_continuity": "reinitialized",
        },
        "start_utc": start_utc,
        "end_utc": end_utc,
        "checkpoint": str(checkpoint_path),
        "checkpoint_revision": arguments.checkpoint_revision,
        "launcher_revision": arguments.launcher_revision,
        "launcher_arguments": vars(arguments),
        "config": dataclasses.asdict(cfg) if cfg is not None else None,
        "episode_results": str(episode_results_path),
        "initial_states": [state_as_list(state) for state in initial_states[: arguments.trials]],
        "sources": {
            "openvla_oft": source_revision(arguments.oft_source),
            "libero": source_revision(arguments.libero_source),
        },
        "packages": {
            "torch": package_version("torch"),
            "transformers": package_version("transformers"),
            "tensorflow": package_version("tensorflow"),
            "robosuite": package_version("robosuite"),
            "mujoco": package_version("mujoco"),
            "imageio": package_version("imageio"),
        },
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata_payload, indent=2, default=str) + "\n"
    )


def run_task_shard(arguments: argparse.Namespace) -> dict:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-openvla-oft")
    os.chdir(arguments.oft_source)
    os.environ["PYTHONPATH"] = os.pathsep.join(
        [arguments.oft_source, arguments.libero_source, os.environ.get("PYTHONPATH", "")]
    )
    sys.path.insert(0, arguments.oft_source)
    sys.path.insert(0, arguments.libero_source)
    os.environ.setdefault("WANDB_DISABLED", "true")
    inert_wandb = types.ModuleType("wandb")
    inert_wandb.__spec__ = importlib.machinery.ModuleSpec("wandb", None)
    sys.modules.setdefault("wandb", inert_wandb)
    from experiments.robot.libero import run_libero_eval as official_eval
    from libero.libero import benchmark

    task_suite = benchmark.get_benchmark_dict()[arguments.suite]()
    task = task_suite.get_task(arguments.task_id)
    initial_states = task_suite.get_task_init_states(arguments.task_id)
    restored = arguments.repeat_initial_state is not None
    if restored != (arguments.sampling_noise is not None) or restored != (
        arguments.decision_candidate is not None
    ):
        raise ValueError(
            "--repeat-initial-state, --sampling-noise and --decision-candidate go together"
        )
    if restored:
        if not 0 <= arguments.repeat_initial_state < len(initial_states):
            raise ValueError("repeat_initial_state must index an official initial state")
        if not np.isfinite(arguments.sampling_noise) or arguments.sampling_noise < 0:
            raise ValueError("sampling_noise must be finite and non-negative")
        if arguments.trials < 1:
            raise ValueError("trials counts continuation seeds and must be positive")
    elif not 1 <= arguments.trials <= len(initial_states):
        raise ValueError(
            f"trials must be between 1 and {len(initial_states)} for the selected task"
        )
    if not 0 <= arguments.start_episode < arguments.trials:
        raise ValueError("start_episode must satisfy 0 <= start_episode < trials")
    evaluation_task_suite = (
        RepeatedInitialStateTaskSuite(
            task_suite, arguments.repeat_initial_state, arguments.start_episode, arguments.trials
        )
        if restored
        else InitialStateOffsetTaskSuite(task_suite, arguments.start_episode)
    )
    output_dir = Path(arguments.local_log_dir)
    episode_results_path = output_dir / "episode_results.json"
    if episode_results_path.exists():
        raise FileExistsError(
            "episode_results.json already exists; use a new attempt directory: "
            f"{episode_results_path}"
        )
    checkpoint_path = checkpoint_view(arguments.checkpoint, output_dir / "checkpoint")
    start_utc = datetime.now(UTC).isoformat()

    cfg = official_eval.GenerateConfig(
        pretrained_checkpoint=str(checkpoint_path),
        task_suite_name=arguments.suite,
        num_trials_per_task=arguments.trials - arguments.start_episode,
        seed=arguments.seed,
        center_crop=True,
        use_wandb=False,
        local_log_dir=str(output_dir),
        run_id_note=arguments.run_note,
    )
    if arguments.open_loop_steps is not None:
        cfg.num_open_loop_steps = arguments.open_loop_steps
    if not 1 <= cfg.num_open_loop_steps <= 8:
        raise ValueError("open-loop execution depth must be between 1 and 8")
    open_loop_plan = None
    if arguments.open_loop_plan is not None:
        open_loop_plan = json.loads(Path(arguments.open_loop_plan).read_text())
        if (
            not isinstance(open_loop_plan, list)
            or len(open_loop_plan) != arguments.trials
            or any(
                isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 8
                for value in open_loop_plan
            )
        ):
            raise ValueError("open_loop_plan must contain one integer from 1 through 8 per trial")
    write_run_metadata(
        arguments,
        cfg,
        task.language,
        initial_states,
        output_dir,
        checkpoint_path,
        start_utc,
        None,
        episode_results_path,
        [],
    )
    official_eval.validate_config(cfg)
    official_eval.set_seed_everywhere(cfg.seed)
    (
        model,
        action_head,
        proprio_projector,
        noisy_action_projector,
        processor,
    ) = official_eval.initialize_model(cfg)
    resize_size = official_eval.get_image_resize_size(cfg)
    log_file, local_log_filepath, run_id = official_eval.setup_logging(cfg)
    episode_records = []
    episode_actions_dir = output_dir / "episode_actions"
    episode_actions_dir.mkdir(parents=True, exist_ok=True)
    active_episode = None
    original_run_episode = official_eval.run_episode
    original_save_rollout_video = official_eval.save_rollout_video
    original_get_action = official_eval.get_action
    original_get_libero_env = official_eval.get_libero_env

    def seeded_libero_env(*env_args, **env_kwargs):
        environment, description = original_get_libero_env(*env_args, **env_kwargs)
        environment.seed(arguments.environment_seed)
        return environment, description

    arms = [arguments.frequency_rows, arguments.time_samples, arguments.uniform_bits]
    if sum(arm is not None for arm in arms) > 1:
        raise ValueError("Choose one of frequency rows, time samples or uniform bits")
    coded = any(arm is not None for arm in arms)

    def write_episode_results() -> None:
        episode_results_path.write_text(json.dumps(episode_records, indent=2, default=str) + "\n")

    def sampled_chunk(action, args, call_index: int) -> list:
        """The Gaussian policy: the released head's chunk plus noise on the six arm axes.
        The decision call draws candidate noise; later calls draw from the continuation seed, so
        every option at a state meets the same noise after its first chunk."""
        bounds = args[1].norm_stats[args[0].unnorm_key]["action"]
        half_range = (np.asarray(bounds["q99"]) - np.asarray(bounds["q01"]))[:ARM_AXES] / 2
        key = (
            (0, arguments.decision_candidate)
            if call_index == 0
            else (1, active_episode["episode_idx"], call_index)
        )
        rng = noise_stream(
            arguments.suite, arguments.task_id, arguments.repeat_initial_state, *key
        )
        noise = rng.standard_normal((len(action), ARM_AXES)) * arguments.sampling_noise * half_range
        dtype = np.asarray(action[0]).dtype
        sampled = []
        for row, row_noise in zip(action, noise, strict=True):
            row = np.asarray(row, dtype=np.float64).copy()
            row[:ARM_AXES] += row_noise
            sampled.append(row.astype(dtype))
        return sampled

    def timed_get_action(*args, **kwargs):
        policy_started = time.perf_counter()
        action = original_get_action(*args, **kwargs)
        if active_episode is not None:
            active_episode["policy_seconds"].append(time.perf_counter() - policy_started)
        call_index = len(active_episode["proposed_action_chunks"])
        if restored:
            action = sampled_chunk(action, args, call_index)
        if coded and (not restored or call_index == 0):
            candidate_binding = hashlib.sha256(
                json.dumps(
                    [
                        arguments.suite,
                        arguments.task_id,
                        active_episode["episode_idx"],
                        call_index,
                        arguments.seed,
                    ]
                ).encode()
            ).hexdigest()
            if arguments.uniform_bits is not None:
                bounds = args[1].norm_stats[args[0].unnorm_key]["action"]
                action, payload = uniform_binned_chunk(
                    action, arguments.uniform_bits, bounds["q01"], bounds["q99"]
                )
            elif arguments.time_samples is not None:
                action, payload = time_sampled_chunk(
                    action,
                    arguments.time_samples,
                    candidate_binding,
                    arguments.quantization_scale,
                )
            else:
                action, payload = frequency_truncated_chunk(
                    action,
                    arguments.frequency_rows,
                    candidate_binding,
                    arguments.preserve_quantized_gripper,
                    arguments.quantization_scale,
                )
            active_episode["spectral_payloads"].append(payload)
        if len(action) > cfg.num_open_loop_steps:
            action = action[: cfg.num_open_loop_steps]
        if active_episode is not None:
            active_episode["proposed_action_chunks"].append(
                [state_as_list(item) for item in action]
            )
        return action

    def timed_run_episode(*args, **kwargs):
        nonlocal active_episode
        episode_index = arguments.start_episode + len(episode_records)
        if open_loop_plan is not None:
            cfg.num_open_loop_steps = open_loop_plan[episode_index]
        active_episode = {
            "task_id": arguments.task_id,
            "episode_idx": episode_index,
            "open_loop_steps": cfg.num_open_loop_steps,
            "proposed_action_chunks": [],
            "policy_seconds": [],
            "spectral_payloads": [],
            "environment_steps": [],
        }
        environment = args[1] if len(args) > 1 else kwargs["env"]
        if restored:
            # A reused environment carries state across episodes that the initial state does not
            # set, so the first chunk would differ between seeds; each rollout gets a fresh one.
            environment, _ = seeded_libero_env(task, cfg.model_family, resolution=cfg.env_img_res)
            args = (args[0], environment, *args[2:]) if len(args) > 1 else args
            if len(args) <= 1:
                kwargs = {**kwargs, "env": environment}
        original_environment_step = environment.step
        step_index = 0

        def recording_environment_step(*step_args, **step_kwargs):
            nonlocal step_index
            action = step_args[0] if step_args else step_kwargs["action"]
            active_episode["environment_steps"].append(
                {"step_idx": step_index, "action": state_as_list(action)}
            )
            step_index += 1
            return original_environment_step(*step_args, **step_kwargs)

        environment.step = recording_environment_step
        started_at = time.time()
        try:
            success, replay_images = original_run_episode(*args, **kwargs)
            if restored:
                replay_images = []
            episode_record = {
                "task_id": active_episode["task_id"],
                "episode_idx": active_episode["episode_idx"],
                "success": bool(success),
                "goal_fraction": final_goal_fraction(environment),
                "maximum_steps": int(official_eval.TASK_MAX_STEPS[cfg.task_suite_name]),
                "simulation_seconds": time.time() - started_at,
                "open_loop_steps": active_episode["open_loop_steps"],
                "action_call_count": len(active_episode["proposed_action_chunks"]),
                "policy_seconds_per_call": active_episode["policy_seconds"],
                "environment_step_count": len(active_episode["environment_steps"]),
            }
            if restored:
                seed = active_episode["episode_idx"]
                episode_record.update(
                    {
                        "initial_state_index": arguments.repeat_initial_state,
                        "continuation_seed": seed,
                        "continuation_seed_sha256": seed_digest(
                            arguments.suite,
                            arguments.task_id,
                            arguments.repeat_initial_state,
                            seed,
                        ),
                        "decision_candidate": arguments.decision_candidate,
                        "sampling_noise": arguments.sampling_noise,
                        "endpoint_state_sha256": hashlib.sha256(
                            np.asarray(environment.get_sim_state(), dtype=np.float64).tobytes()
                        ).hexdigest(),
                    }
                )
            if coded:
                episode_record["frequency_rows"] = arguments.frequency_rows
                episode_record["time_samples"] = arguments.time_samples
                episode_record["uniform_bits"] = arguments.uniform_bits
                episode_record["preserve_quantized_gripper"] = arguments.preserve_quantized_gripper
                episode_record["payload_bits_per_call"] = [
                    payload["payload_bits"] for payload in active_episode["spectral_payloads"]
                ]
                episode_record["payload_bits"] = sum(episode_record["payload_bits_per_call"])
            action_path = episode_actions_dir / f"episode-{active_episode['episode_idx']:03d}.json"
            action_path.write_text(
                json.dumps(
                    {
                        **episode_record,
                        "proposed_action_chunks": active_episode["proposed_action_chunks"],
                        "spectral_payloads": active_episode["spectral_payloads"],
                        "environment_steps": active_episode["environment_steps"],
                    }
                )
                + "\n"
            )
            episode_record["action_path"] = str(action_path)
            episode_records.append(episode_record)
            write_episode_results()
            return success, replay_images
        finally:
            environment.step = original_environment_step
            if restored:
                environment.close()
            active_episode = None

    def timed_save_rollout_video(*args, **kwargs):
        if arguments.no_video or restored:
            return None
        started_at = time.time()
        video_args = args
        video_kwargs = kwargs
        if arguments.start_episode and episode_records:
            video_args = list(args)
            video_index = arguments.start_episode + len(episode_records)
            if len(video_args) >= 2:
                video_args[1] = video_index
            else:
                video_kwargs = {**kwargs, "idx": video_index}
        video_path = original_save_rollout_video(*video_args, **video_kwargs)
        if episode_records:
            episode_records[-1]["video_seconds"] = time.time() - started_at
            episode_records[-1]["video_path"] = video_path
            write_episode_results()
        return video_path

    official_eval.run_episode = timed_run_episode
    official_eval.save_rollout_video = timed_save_rollout_video
    official_eval.get_action = timed_get_action
    official_eval.get_libero_env = seeded_libero_env
    total_episodes, total_successes = official_eval.run_task(
        cfg,
        evaluation_task_suite,
        arguments.task_id,
        model,
        resize_size,
        processor,
        action_head,
        proprio_projector,
        noisy_action_projector,
        log_file=log_file,
    )
    success_rate = total_successes / total_episodes if total_episodes else 0.0
    official_eval.log_message(f"Final results: task_id={arguments.task_id}", log_file)
    official_eval.log_message(f"Total episodes: {total_episodes}", log_file)
    official_eval.log_message(f"Total successes: {total_successes}", log_file)
    official_eval.log_message(f"Overall success rate: {success_rate:.4f}", log_file)
    log_file.close()
    end_utc = datetime.now(UTC).isoformat()
    write_run_metadata(
        arguments,
        cfg,
        task.language,
        initial_states,
        output_dir,
        checkpoint_path,
        start_utc,
        end_utc,
        episode_results_path,
        [record["episode_idx"] for record in episode_records],
    )
    return {
        "run_id": run_id,
        "log_file": local_log_filepath,
        "task_id": arguments.task_id,
        "start_episode": arguments.start_episode,
        "episode_indices": list(range(arguments.start_episode, arguments.trials)),
        "total_episodes": total_episodes,
        "total_successes": total_successes,
        "success_rate": success_rate,
    }


if __name__ == "__main__":
    print(json.dumps(run_task_shard(parse_arguments()), sort_keys=True))
