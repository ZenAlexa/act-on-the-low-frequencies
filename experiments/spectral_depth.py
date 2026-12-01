#!/usr/bin/env python3
"""Matched depth interventions: the executed chunk of every row count of one frozen candidate."""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

import fpe

ROOTS = tuple(
    (suite, task, state, "test")
    for suite, tasks in {
        "libero_spatial": (4, 5),
        "libero_object": (1, 8),
        "libero_goal": (3, 8),
        "libero_10": (4, 8),
    }.items()
    for task in tasks
    for state in (21, 28)
)
EXPERIMENT_ID = "decision-sufficient-action-tokens/spectral-depth-s4-v1"
NEW_LEVELS = ("rows2", "rows4", "raw")
ACTION_PROJECTION = "coordinatewise_clip_to_env_action_spec_v1"


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def array_sha256(array: np.ndarray) -> str:
    value = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode("ascii"))
    digest.update(canonical_json(list(value.shape)))
    digest.update(value.tobytes(order="C"))
    return digest.hexdigest()


def action_box_bounds(
    action_low: np.ndarray | Sequence[float] | float,
    action_high: np.ndarray | Sequence[float] | float,
    *,
    action_dim: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate and broadcast the physical action box for one action chunk."""

    if isinstance(action_dim, bool) or not isinstance(action_dim, int) or action_dim <= 0:
        raise ValueError("action_dim must be a positive integer")
    low = np.asarray(action_low, dtype=np.float64)
    high = np.asarray(action_high, dtype=np.float64)
    try:
        low = np.broadcast_to(low, (action_dim,)).copy()
        high = np.broadcast_to(high, (action_dim,)).copy()
    except ValueError as error:
        raise ValueError("action bounds must broadcast to the action dimension") from error
    if not np.isfinite(low).all() or not np.isfinite(high).all() or np.any(low > high):
        raise ValueError("action bounds must be finite and ordered")
    return low, high


def project_action_chunk(
    action_chunk: np.ndarray,
    *,
    action_low: np.ndarray | Sequence[float] | float,
    action_high: np.ndarray | Sequence[float] | float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Project a decoded chunk onto the declared executable action box."""

    action = np.asarray(action_chunk, dtype=np.float64)
    if action.ndim != 2 or not action.shape[0] or not action.shape[1]:
        raise ValueError("action_chunk must have shape [horizon, action_dim]")
    if not np.isfinite(action).all():
        raise ValueError("action_chunk must be finite")
    low, high = action_box_bounds(action_low, action_high, action_dim=action.shape[1])
    projected = np.ascontiguousarray(np.clip(action, low[None, :], high[None, :]))
    difference = projected - action
    return projected, {
        "contract": ACTION_PROJECTION,
        "clipped_element_count": int(np.count_nonzero(difference)),
        "projection_l2": float(np.linalg.norm(difference)),
        "projection_linf": float(np.max(np.abs(difference), initial=0.0)),
    }


def projected_tail_l2(
    prefix_action: np.ndarray,
    full_action: np.ndarray,
    *,
    residual_tail_l2_upper: float,
) -> float:
    """Check that action-box projection preserves the paid spectral certificate."""

    prefix = np.asarray(prefix_action, dtype=np.float64)
    full = np.asarray(full_action, dtype=np.float64)
    upper = float(residual_tail_l2_upper)
    if prefix.shape != full.shape or prefix.ndim != 2:
        raise ValueError("projected prefix and full actions must share a two-dimensional shape")
    if not np.isfinite(prefix).all() or not np.isfinite(full).all():
        raise ValueError("projected actions must be finite")
    if not math.isfinite(upper) or upper < 0:
        raise ValueError("residual_tail_l2_upper must be finite and nonnegative")
    distance = float(np.linalg.norm(prefix - full))
    tolerance = 64 * np.finfo(np.float64).eps * max(1.0, upper, distance)
    if distance > upper + tolerance:
        raise ValueError("projected action distance exceeds the paid spectral certificate")
    return distance


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        stream.write(
            json.dumps(
                payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
            ).encode()
        )
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def intervention_actions(candidate, raw, low, high):
    """Bind every depth to the frozen candidate and validate both reused decodes."""
    raw = np.asarray(raw, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != 7 or not np.isfinite(raw).all():
        raise ValueError("Raw candidate requires finite seven-dimensional actions")
    quantized = np.rint(fpe.temporal_dct(raw) * 10.0).astype(np.int64)
    checks = {
        "raw_action_sha256": array_sha256(raw) == candidate["raw_action_sha256"],
        "quantized_coefficients_sha256": array_sha256(quantized)
        == candidate["quantized_coefficients_sha256"],
    }
    if not all(checks.values()):
        raise ValueError(
            f"Frozen raw candidate identity differs at candidate "
            f"{candidate['candidate_index']}: {checks}"
        )
    norms = np.linalg.norm(quantized.astype(np.float64), axis=1)
    order = tuple(sorted(range(len(quantized)), key=lambda row: (-norms[row], row)))
    code = fpe.encode_quantized(
        quantized,
        binding=candidate["candidate_binding_sha256"],
        scale=10.0,
        frequency_order=order,
    )
    full = np.asarray(candidate["full"]["executable_action"], dtype=np.float64)
    projected_raw, raw_projection = project_action_chunk(
        raw, action_low=low, action_high=high
    )
    levels = {}
    for name, rows in (("prefix", 1), ("rows2", 2), ("rows4", 4), ("full", len(raw))):
        decoded = fpe.decode(code.message(rows), binding=candidate["candidate_binding_sha256"])
        action, projection = project_action_chunk(decoded.chunk, action_low=low, action_high=high)
        decode_difference = 0.0
        if name in ("prefix", "full"):
            saved_action = np.asarray(candidate[name]["executable_action"], dtype=np.float64)
            decode_difference = projected_tail_l2(
                action, saved_action, residual_tail_l2_upper=0.0
            )
            action = saved_action
            if array_sha256(action) != candidate[name]["executable_action_sha256"]:
                raise ValueError(f"Frozen {name} executable action differs")
            if code.bits(rows) != candidate[name]["cumulative_bits"]:
                raise ValueError(f"Frozen {name} wire cost differs")
        equivalent = name in ("rows2", "rows4") and not np.any(quantized[list(order[rows:])])
        if equivalent:
            decode_difference = projected_tail_l2(action, full, residual_tail_l2_upper=0.0)
            action = full
        levels[name] = {
            "equivalent_reference_level": "full" if equivalent else None,
            "nonzero_omitted_rows": int(
                np.count_nonzero(np.any(quantized[list(order[rows:])] != 0, axis=1))
            ),
            "frequencies_paid": rows,
            "cumulative_bits": code.bits(rows),
            "full_wire_fraction": code.bits(rows) / code.bits(code.horizon),
            "residual_tail_l2_upper": decoded.residual_upper,
            "action_l2_to_full": float(np.linalg.norm(action - full)),
            "action_l2_to_raw": float(np.linalg.norm(action - projected_raw)),
            "executable_action": action.tolist(),
            "executable_action_sha256": array_sha256(action),
            "decoded_l2_to_saved_action": decode_difference,
            "action_projection": projection,
        }
    action, projection = projected_raw, raw_projection
    levels["raw"] = {
        "frequencies_paid": None,
        "cumulative_bits": None,
        "action_l2_to_full": float(np.linalg.norm(action - full)),
        "action_l2_to_raw": float(np.linalg.norm(action - projected_raw)),
        "executable_action": action.tolist(),
        "executable_action_sha256": array_sha256(action),
        "action_projection": projection,
    }
    return levels
