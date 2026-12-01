#!/usr/bin/env python3
"""Summarize the matched row-count interventions on the restored LaRA-VLA and Flex-pi states."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np
import spectral_depth as depth

import fpe

RESULTS = Path(__file__).resolve().parents[1] / "results"


def candidate_geometry(model, key, candidate):
    levels = depth.intervention_actions(candidate, candidate["raw_action"], [-1.0] * 7, [1.0] * 7)
    quantized = np.rint(fpe.temporal_dct(np.asarray(candidate["raw_action"])) * 10.0)
    nonzero_rows = int(np.count_nonzero(np.any(quantized != 0, axis=1)))
    return [
        {
            "model": model,
            "suite": key[0],
            "task_id": key[1],
            "initial_state_index": key[2],
            "candidate_index": candidate["candidate_index"],
            "level": level,
            "candidate_binding_sha256": candidate["candidate_binding_sha256"],
            "paid_rows": metadata["frequencies_paid"],
            "full_quantized_nonzero_rows": nonzero_rows,
            "omitted_nonzero_rows": metadata.get("nonzero_omitted_rows"),
            "equivalent_reference_level": metadata.get("equivalent_reference_level"),
            "cumulative_bits": metadata["cumulative_bits"],
            "action_l2_to_projected_raw": metadata["action_l2_to_raw"],
            "action_l2_to_full": metadata["action_l2_to_full"],
        }
        for level, metadata in levels.items()
    ]


def depth_geometry(geometry):
    return [
        {
            "level": level,
            "candidate_count": len(selected),
            "mean_action_l2_to_projected_raw": mean(
                row["action_l2_to_projected_raw"] for row in selected
            ),
            "mean_cumulative_bits": mean(row["cumulative_bits"] for row in selected)
            if level != "raw"
            else None,
            "full_equivalent_candidate_count": sum(
                row["omitted_nonzero_rows"] == 0 for row in selected
            ),
        }
        for level in ("prefix", "rows2", "rows4", "full", "raw")
        if (selected := [row for row in geometry if row["level"] == level])
    ]


def analyze(paths=()):
    roots = {}
    sources = []
    geometry = []
    for path in sorted(
        (RESULTS / "decision-adaptive-successive-refinement").glob(
            "independent-continuation-v1-*.json"
        )
    ):
        if path.name.endswith("analysis.json"):
            continue
        payload = json.loads(path.read_bytes())
        sources.append(path.relative_to(RESULTS).as_posix())
        for root in payload["results"]["root_records"]:
            key = tuple(root[name] for name in ("suite", "task_id", "initial_state_index", "split"))
            if key in depth.ROOTS:
                roots[("FlexPi", *key)] = root
    for path in sorted((RESULTS / "frontier-lara-libero").glob("independent-root*.json")):
        root = json.loads(path.read_bytes())["results"]
        key = tuple(root[name] for name in ("suite", "task_id", "initial_state_index", "split"))
        roots[("LaRA", *key)] = root
        for candidate in root["candidate_bank"]["candidates"]:
            geometry.extend(candidate_geometry("LaRA", key, candidate))
        sources.append(path.relative_to(RESULTS).as_posix())
    if len(roots) != 32:
        raise ValueError(
            "Spectral-depth analysis requires the sixteen LaRA-VLA and sixteen Flex-pi states"
        )
    flexpi_geometry = []
    identity_path = RESULTS / "spectral-depth-s4-v1/flexpi-identity.json"
    identity = json.loads(identity_path.read_bytes())
    for root in identity["root_records"]:
        key = tuple(root["raw_identity"]["root"])
        reference = roots[("FlexPi", *key)]
        if root["root_state_sha256"] != reference["root_state_sha256"]:
            raise ValueError("FlexPi raw geometry refers to another physical state")
        for candidate, saved in zip(root["candidates"], reference["candidates"], strict=True):
            if candidate["candidate_binding_sha256"] != saved["candidate_binding_sha256"]:
                raise ValueError("FlexPi raw geometry refers to another candidate")
            flexpi_geometry.extend(candidate_geometry("FlexPi", key, candidate))
    sources.append(identity_path.relative_to(RESULTS).as_posix())
    added = 0
    equivalent_reuse = 0
    for path in paths:
        payload = json.loads(Path(path).read_bytes())
        if payload.get("status") != "complete" or not payload.get("scientific_result"):
            raise ValueError("Spectral-depth input requires completed scientific trajectories")
        additions = payload.get("root_records") or [payload["results"]]
        for new in additions:
            key = (
                new["model"],
                *(new[name] for name in ("suite", "task_id", "initial_state_index", "split")),
            )
            baseline = roots[key]
            if baseline["root_state_sha256"] != new["root_state_sha256"]:
                raise ValueError("Spectral-depth input refers to another physical state")
            for candidate, source in zip(baseline["candidates"], new["candidates"], strict=True):
                for field in ("candidate_index", "candidate_binding_sha256", "raw_action_sha256"):
                    if candidate[field] != source[field]:
                        raise ValueError("Spectral-depth input refers to another candidate")
                for level in depth.NEW_LEVELS:
                    if level in candidate:
                        raise ValueError("Spectral-depth trajectory input repeats a level")
                    samples = source[level]["population"]
                    if [sample["sample_index"] for sample in samples] != [0, 1, 2, 3]:
                        raise ValueError("Spectral-depth continuation population is incomplete")
                    for sample, reference in zip(
                        samples, candidate["prefix"]["population"], strict=True
                    ):
                        if (
                            sample["continuation_seed_sha256"]
                            != reference["continuation_seed_sha256"]
                        ):
                            raise ValueError("Spectral-depth continuation pairing differs")
                    candidate[level] = source[level]
                    added += len(samples)
                    equivalent_reuse += sum(
                        sample.get("reused_equivalence", False) for sample in samples
                    )
        sources.append(str(path))
    records = []
    root_records = []
    for key, root in roots.items():
        model, suite, task, state, split = key
        for level in ("prefix", "rows2", "rows4", "full", "raw"):
            if any(level not in candidate for candidate in root["candidates"]):
                continue
            costs, successes, deltas, full_success_changes, bits = [], [], [], [], []
            success_pairs, step_changes, goal_changes = [], [], []
            for candidate in root["candidates"]:
                metadata = candidate[level]
                if metadata["cumulative_bits"] is not None:
                    bits.append(metadata["cumulative_bits"])
                for sample, full in zip(
                    metadata["population"], candidate["full"]["population"], strict=True
                ):
                    costs.append(sample["physical_cost"])
                    successes.append(int(sample["success"]))
                    deltas.append(sample["physical_cost"] - full["physical_cost"])
                    full_success_changes.append(int(sample["success"]) - int(full["success"]))
                    success_pairs.append((bool(sample["success"]), bool(full["success"])))
                    step_changes.append(sample["executed_steps"] - full["executed_steps"])
                    goal_changes.append(sample["goal_fraction"] != full["goal_fraction"])
            root_records.append(
                {
                    "model": model,
                    "suite": suite,
                    "task_id": task,
                    "initial_state_index": state,
                    "level": level,
                    "trajectory_count": len(costs),
                    "success_count": sum(successes),
                    "mean_physical_cost": mean(costs),
                    "mean_cost_change_to_full": mean(deltas),
                    "success_change_to_full": sum(full_success_changes),
                    "mean_candidate_bits": mean(bits) if bits else None,
                    "matched_success_counts": {
                        name: success_pairs.count(pair)
                        for name, pair in (
                            ("both_success", (True, True)),
                            ("level_success_full_failure", (True, False)),
                            ("level_failure_full_success", (False, True)),
                            ("both_failure", (False, False)),
                        )
                    },
                    "matched_step_counts": {
                        "fewer": sum(value < 0 for value in step_changes),
                        "equal": step_changes.count(0),
                        "more": sum(value > 0 for value in step_changes),
                    },
                    "goal_fraction_changed_count": sum(goal_changes),
                    "maximum_absolute_cost_change_to_full": max(abs(value) for value in deltas),
                }
            )
    for model in ("FlexPi", "LaRA"):
        for level in ("prefix", "rows2", "rows4", "full", "raw"):
            selected = [
                row for row in root_records if row["model"] == model and row["level"] == level
            ]
            if not selected:
                continue
            records.append(
                {
                    "model": model,
                    "level": level,
                    "root_count": len(selected),
                    "trajectory_count": sum(row["trajectory_count"] for row in selected),
                    "success_count": sum(row["success_count"] for row in selected),
                    "mean_physical_cost": mean(row["mean_physical_cost"] for row in selected),
                    "mean_cost_change_to_full": mean(
                        row["mean_cost_change_to_full"] for row in selected
                    ),
                    "success_change_to_full": sum(
                        row["success_change_to_full"] for row in selected
                    ),
                    "mean_candidate_bits": mean(row["mean_candidate_bits"] for row in selected)
                    if level != "raw"
                    else None,
                    **{
                        field: {
                            name: sum(row[field][name] for row in selected)
                            for name in selected[0][field]
                        }
                        for field in ("matched_success_counts", "matched_step_counts")
                    },
                    "goal_fraction_changed_count": sum(
                        row["goal_fraction_changed_count"] for row in selected
                    ),
                    "maximum_absolute_cost_change_to_full": max(
                        row["maximum_absolute_cost_change_to_full"] for row in selected
                    ),
                }
            )
    return {
        "schema": "dsat-spectral-depth-analysis-v1",
        "experiment_id": depth.EXPERIMENT_ID,
        "scientific_result": True,
        "claim_boundary": (
            "Fixed-candidate matched spectral-depth intervention. Each by_model_level cell "
            "defines its observed coverage through root_count and trajectory_count."
        ),
        "covered_levels_by_model": {
            model: [row["level"] for row in records if row["model"] == model]
            for model in ("FlexPi", "LaRA")
        },
        "new_completed_trajectories": added - equivalent_reuse,
        "new_completed_logical_assignments": added,
        "reused_equivalent_assignments": equivalent_reuse,
        "total_logical_assignments": 1024 + added,
        "reused_trajectories": 1024,
        "new_trajectory_ceiling": 1536,
        "sources": sources,
        "by_model_level": records,
        "by_root_level": root_records,
        "lara_candidate_geometry": geometry,
        "lara_depth_geometry": depth_geometry(geometry),
        "flexpi_candidate_geometry": flexpi_geometry,
        "flexpi_depth_geometry": depth_geometry(flexpi_geometry),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--new-result", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.new_result)
    depth.write_json(args.output, result)
    print(json.dumps(result["by_model_level"], indent=2))


if __name__ == "__main__":
    main()
