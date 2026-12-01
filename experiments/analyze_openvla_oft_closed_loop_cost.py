"""Cost-account OpenVLA-OFT closed-loop LIBERO runs under the paper's bit price table."""

from __future__ import annotations

TRANSMITTED_BITS_BY_RECEIVED_ROW_COUNT = {1: 560, 2: 720, 4: 952, 8: 1328}

DEFAULT_GENERATED_ACTION_CHUNK_LENGTH = 8


def generated_action_chunk_length(evaluation: dict) -> int:
    if "generated_action_chunk_length" in evaluation:
        return evaluation["generated_action_chunk_length"]
    diagnosis = evaluation.get("diagnosis", {})
    if "generated_action_chunk_length" in diagnosis:
        return diagnosis["generated_action_chunk_length"]
    return DEFAULT_GENERATED_ACTION_CHUNK_LENGTH


def execution_depth_for_run(evaluation: dict, run: dict) -> int:
    if "execution_depth" in run:
        return run["execution_depth"]
    if "execution_depth" in evaluation:
        return evaluation["execution_depth"]
    raise ValueError("run declares no execution depth and evaluation carries none either")


def execution_semantics_for_run(
    evaluation: dict, run: dict, chunk_length: int, execution_depth: int
) -> str:
    if isinstance(run.get("execution_semantics"), str):
        return run["execution_semantics"]
    declared = evaluation.get("execution_semantics")
    if isinstance(declared, str):
        return declared
    if execution_depth == chunk_length:
        return "full-chunk"
    raise ValueError("run execution semantics cannot be resolved from the aggregate")


def execution_mode_label(execution_semantics: str, execution_depth: int) -> str:
    if execution_semantics == "full-chunk":
        return f"depth{execution_depth}"
    if execution_semantics == "prefix-depth":
        return f"prefix-depth{execution_depth}"
    if execution_semantics == "legacy-deque-tail":
        return f"fixed-depth{execution_depth}"
    raise ValueError(f"unsupported execution semantics {execution_semantics!r}")


def received_row_count_per_call(
    execution_semantics: str, execution_depth: int, chunk_length: int
) -> int:
    if execution_semantics == "prefix-depth":
        return execution_depth
    if execution_semantics in ("full-chunk", "legacy-deque-tail"):
        return chunk_length
    raise ValueError(f"unsupported execution semantics {execution_semantics!r}")


def transmitted_bits_for_row_count(row_count: int) -> int:
    if row_count not in TRANSMITTED_BITS_BY_RECEIVED_ROW_COUNT:
        raise ValueError(f"no paper bit price is registered for {row_count} received rows")
    return TRANSMITTED_BITS_BY_RECEIVED_ROW_COUNT[row_count]


def cost_accounting_row(source_name: str, evaluation: dict, run: dict) -> dict:
    chunk_length = generated_action_chunk_length(evaluation)
    execution_depth = execution_depth_for_run(evaluation, run)
    execution_semantics = execution_semantics_for_run(
        evaluation, run, chunk_length, execution_depth
    )
    received_row_count = received_row_count_per_call(
        execution_semantics, execution_depth, chunk_length
    )
    policy_calls = run["costs"]["action_call_count"]["total"]
    executed_rows = run["costs"]["environment_step_count"]["total"]
    episodes_requested = run["episodes_requested"]
    episodes_completed = run["episodes_completed"]
    success_rate = run.get("success_rate")
    return {
        "suite": run["suite"],
        "task_id": run["task_id"],
        "execution_mode": execution_mode_label(execution_semantics, execution_depth),
        "execution_semantics": execution_semantics,
        "execution_depth": execution_depth,
        "prefix_receive_valid": execution_semantics == "prefix-depth",
        "policy_calls": policy_calls,
        "generated_action_chunk_length": chunk_length,
        "generated_rows": policy_calls * chunk_length,
        "executed_rows": executed_rows,
        "received_rows_per_call": received_row_count,
        "transmitted_bits_per_call": transmitted_bits_for_row_count(received_row_count),
        "transmitted_bits": policy_calls * transmitted_bits_for_row_count(received_row_count),
        "episodes_requested": episodes_requested,
        "episodes_completed": episodes_completed,
        "episode_completion_fraction": episodes_completed / episodes_requested,
        "successes": run["successes"],
        "success_rate": success_rate,
        "success_rate_completed": run.get("success_rate_completed", success_rate),
        "partial": episodes_completed != episodes_requested,
        "source_aggregate": source_name,
    }

