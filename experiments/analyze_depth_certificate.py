#!/usr/bin/env python3
"""Certify execution depth on one graph of absolute, paired and calibrated depth edges."""

from __future__ import annotations

import argparse
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path

from pairgap import clopper_pearson_lower, clopper_pearson_upper

CANDIDATE_COUNT = 4
OPTION_COUNT = 2 * CANDIDATE_COUNT
REFERENCE = OPTION_COUNT
STATE_ERROR = 0.05
DEPTH_ERROR = STATE_ERROR / 2
ONLINE_ERROR = STATE_ERROR / 2
TOLERANCES = (0.05, 0.10)
PAIR_BUDGETS = (16, 32, 48, 64)
ARMS = {
    "unified": ("absolute", "paired", "depth"),
    "absolute": ("absolute",),
    "paired_depth": ("paired", "depth"),
    "on_demand_receipt": ("receive_incumbent",),
    "receive_then_execute_full": ("receive_all",),
}


def set_bank_size(candidates: int) -> None:
    global CANDIDATE_COUNT, OPTION_COUNT, REFERENCE
    CANDIDATE_COUNT, OPTION_COUNT = candidates, 2 * candidates
    REFERENCE = OPTION_COUNT


def load_panel(panel: Path) -> dict[int, dict[int, dict[int, int]]]:
    states: dict = defaultdict(lambda: defaultdict(dict))
    for unit in json.loads(panel.read_text())["units"]:
        for record in unit["checkpoint_snapshot"]["records"]:
            identity = record["identity"]
            states[unit["root_index"]][identity["arm_index"]][identity["seed"]] = 1 - int(
                record["outcome"]["success"]
            )
    return {state: dict(options) for state, options in states.items()}


def load_depth_panel(directory: Path) -> tuple[dict, dict[int, list[int]]]:
    """Flex-π LIBERO-10 depth-panel shards: option 2c is candidate c's prefix and 2c + 1 its full
    code, and the seed is the continuation sample index, whose seed digest every option shares."""
    outcomes: dict = defaultdict(lambda: defaultdict(dict))
    seed_digests: dict = defaultdict(dict)
    for path in sorted(directory.glob("*.json")):
        shard = json.loads(path.read_text())
        if shard["status"] != "complete" or not shard["scientific_result"]:
            raise ValueError(f"{path.name} is not a complete scientific shard")
        for root in shard["results"]["root_records"]:
            label = (root["task_id"], root["initial_state_index"])
            for candidate in root["candidates"]:
                for depth, offset in (("prefix", 0), ("full", 1)):
                    option = 2 * candidate["candidate_index"] + offset
                    for record in candidate[depth]["population"]:
                        seed = record["sample_index"]
                        digest = record["continuation_seed_sha256"]
                        if seed_digests[label].setdefault(seed, digest) != digest:
                            raise ValueError(f"{label} option {option} seed {seed} is unpaired")
                        if seed in outcomes[label][option]:
                            raise ValueError(f"{label} option {option} repeats seed {seed}")
                        outcomes[label][option][seed] = 1 - int(record["success"])
    states, labels = {}, {}
    for index, label in enumerate(sorted(outcomes)):
        # A bank of fewer candidates keeps candidates 0 .. K-1 of each state.
        options = {option: rows for option, rows in outcomes[label].items() if option < OPTION_COUNT}
        if sorted(options) != list(range(OPTION_COUNT)) or any(
            set(costs) != set(seed_digests[label]) for costs in options.values()
        ):
            raise ValueError(f"{label} lacks an option or a shared seed")
        states[index] = {option: dict(options[option]) for option in range(OPTION_COUNT)}
        labels[index] = list(label)
    return states, labels


def split(costs: dict[int, int], parity: int) -> dict[int, int]:
    return {seed: cost for seed, cost in costs.items() if seed % 2 == parity}


def shared_pairs(
    first: dict[int, int], second: dict[int, int], budget: int
) -> list[tuple[int, int]]:
    seeds = sorted(set(first) & set(second))[:budget]
    return [(first[seed], second[seed]) for seed in seeds]


def depth_gap_upper(costs: dict[int, dict[int, int]], parity: int) -> tuple[int, int]:
    worse = trials = 0
    for candidate in range(CANDIDATE_COUNT):
        for prefix, full in shared_pairs(
            split(costs[2 * candidate], parity), split(costs[2 * candidate + 1], parity), 10**9
        ):
            worse += prefix > full
            trials += 1
    return worse, trials


def pooled_depth_bound(states, excluded: int) -> float:
    worse = trials = 0
    for state, costs in states.items():
        if state != excluded:
            count, total = depth_gap_upper(costs, 0)
            worse += count
            trials += total
    return clopper_pearson_upper(worse, trials, DEPTH_ERROR)


def candidate_depth_upper(costs, candidate: int) -> float:
    pairs = shared_pairs(split(costs[2 * candidate], 0), split(costs[2 * candidate + 1], 0), 10**9)
    return clopper_pearson_upper(sum(p > f for p, f in pairs), len(pairs), DEPTH_ERROR)


def conformal_depth_bound(states, excluded: int) -> float:
    scores = sorted(
        max(candidate_depth_upper(costs, c) for c in range(CANDIDATE_COUNT))
        for state, costs in states.items()
        if state != excluded
    )
    rank = math.ceil((len(scores) + 1) * (1 - DEPTH_ERROR))
    return 1.0 if rank > len(scores) else scores[rank - 1]


def shortest_paths(weights: dict[tuple[int, int], float], size: int) -> list[list[float]]:
    distance = [[0.0 if i == j else math.inf for j in range(size)] for i in range(size)]
    for (source, target), weight in weights.items():
        distance[source][target] = min(distance[source][target], weight)
    for middle, source, target in itertools.product(range(size), repeat=3):
        through = distance[source][middle] + distance[middle][target]
        if through < distance[source][target]:
            distance[source][target] = through
    return distance


def upper_on(costs: dict[int, int], budget: int, error: float) -> tuple[float, set[int]]:
    seeds = sorted(costs)[:budget]
    return clopper_pearson_upper(sum(costs[s] for s in seeds), len(seeds), error), set(seeds)


def signed_upper(target: dict[int, int], source: dict[int, int], budget: int, error: float):
    seeds = sorted(set(target) & set(source))[:budget]
    ahead = sum(target[s] > source[s] for s in seeds)
    behind = sum(target[s] < source[s] for s in seeds)
    bound = clopper_pearson_upper(ahead, len(seeds), error / 2) - clopper_pearson_lower(
        behind, len(seeds), error / 2
    )
    return bound, set(seeds)


def incumbent_graph(families, certification, depth_bound: float, budget: int, error: float):
    weights = dict.fromkeys(itertools.permutations(range(OPTION_COUNT + 1), 2), 1.0)
    for option in range(OPTION_COUNT):
        weights[option, REFERENCE] = 0.0
    used: dict[int, set[int]] = defaultdict(set)
    if "absolute" in families:
        weights[REFERENCE, 0], seeds = upper_on(certification[0], budget, error)
        used[0] |= seeds
    if "paired" in families:
        for c in range(1, CANDIDATE_COUNT):
            weights[2 * c, 0], seeds = signed_upper(
                certification[0], certification[2 * c], budget, error
            )
            used[0] |= seeds
            used[2 * c] |= seeds
    if "depth" in families:
        for c in range(CANDIDATE_COUNT):
            weights[2 * c + 1, 2 * c] = depth_bound
    return weights, used


def incumbent_regret(families, certification, depth_bound: float, budget: int, error: float):
    weights, used = incumbent_graph(families, certification, depth_bound, budget, error)
    distance = shortest_paths(weights, OPTION_COUNT + 1)
    regret = max(distance[source][0] for source in range(OPTION_COUNT))
    return regret, sum(len(seeds) for seeds in used.values())


def witness(arm: str, costs, depth_bound: float, budget: int) -> dict:
    """The maximizing source of the executed option's regret and its shortest path."""
    families = ARMS[arm]
    certification = {option: split(costs[option], 0) for option in range(OPTION_COUNT)}
    bounds = max(1, ("absolute" in families) + ("paired" in families) * (CANDIDATE_COUNT - 1))
    weights, _ = incumbent_graph(
        families, certification, depth_bound, budget, ONLINE_ERROR / bounds
    )
    distance = shortest_paths(weights, OPTION_COUNT + 1)
    source = max(range(OPTION_COUNT), key=lambda option: distance[option][0])
    path = [source]
    while path[-1] != 0:
        node = path[-1]
        path.append(
            next(
                step
                for step in range(OPTION_COUNT + 1)
                if step not in path
                and math.isclose(weights[node, step] + distance[step][0], distance[node][0])
            )
        )
    return {
        "source": source,
        "path": ["z" if node == REFERENCE else node for node in path],
        "edges": [weights[a, b] for a, b in itertools.pairwise(path)],
        "regret": distance[source][0],
    }


def discordance(costs) -> dict[str, list[int]]:
    """Certification seeds where the executed option fails and a rival succeeds, and the reverse."""
    executed = split(costs[0], 0)
    counts = {}
    for option in range(1, OPTION_COUNT):
        pairs = shared_pairs(executed, split(costs[option], 0), 10**9)
        counts[str(option)] = [sum(a > b for a, b in pairs), sum(a < b for a, b in pairs)]
    return counts


def certify(arm: str, costs, depth_bound: float, budget: int, prefix_bits: int, full_bits: int):
    families = ARMS[arm]
    certification = {option: split(costs[option], 0) for option in range(OPTION_COUNT)}
    prefix_bits_total = CANDIDATE_COUNT * prefix_bits
    if "receive_all" in families:
        regret, seeds = upper_on(certification[1], budget, ONLINE_ERROR)
        return 1, regret, CANDIDATE_COUNT * full_bits, len(seeds)
    if "receive_incumbent" in families:
        regret, seeds = upper_on(certification[0], budget, ONLINE_ERROR / 2)
        if regret <= min(TOLERANCES):
            return 0, regret, prefix_bits_total, len(seeds)
        full_regret, full_seeds = upper_on(certification[1], budget, ONLINE_ERROR / 2)
        executed, best = (0, regret) if regret <= full_regret else (1, full_regret)
        return (
            executed,
            best,
            prefix_bits_total + full_bits - prefix_bits,
            len(seeds) + len(full_seeds),
        )
    bounds = max(1, ("absolute" in families) + ("paired" in families) * (CANDIDATE_COUNT - 1))
    regret, rollouts = incumbent_regret(
        families, certification, depth_bound, budget, ONLINE_ERROR / bounds
    )
    return 0, regret, prefix_bits_total, rollouts


def audit_regret(costs, executed: int) -> float:
    means = {
        option: sum(values) / len(values)
        for option in range(OPTION_COUNT)
        if (values := list(split(costs[option], 1).values()))
    }
    return means[executed] - min(means.values())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--panel", type=Path)
    source.add_argument("--depth-panel", type=Path)
    parser.add_argument("--depth-calibration", choices=("pooled", "conformal"), required=True)
    parser.add_argument("--prefix-bits", type=int, required=True)
    parser.add_argument("--full-bits", type=int, required=True)
    parser.add_argument("--tolerance", nargs="+", type=float, default=list(TOLERANCES))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--candidates",
        type=int,
        default=CANDIDATE_COUNT,
        help="bank size K of a --depth-panel; K = 1 keeps each state's candidate 0 and its full code",
    )
    args = parser.parse_args()
    if args.candidates != CANDIDATE_COUNT:
        if not 1 <= args.candidates <= CANDIDATE_COUNT:
            parser.error("--candidates selects a smaller bank of a --depth-panel or --panel")
        set_bank_size(args.candidates)
    labels = None
    if args.depth_panel:
        states, labels = load_depth_panel(args.depth_panel)
    else:
        states = load_panel(args.panel)
    calibrate = pooled_depth_bound if args.depth_calibration == "pooled" else conformal_depth_bound
    rows = []
    for state, costs in sorted(states.items()):
        depth_bound = calibrate(states, state)
        for arm, budget in itertools.product(ARMS, PAIR_BUDGETS):
            executed, regret, bits, rollouts = certify(
                arm, costs, depth_bound, budget, args.prefix_bits, args.full_bits
            )
            rows.append(
                {
                    "state": state,
                    "arm": arm,
                    "pair_budget": budget,
                    "executed_option": executed,
                    "executed_depth": "full" if executed % 2 else "prefix",
                    "certified_regret": regret,
                    "bits": bits,
                    "unique_rollouts": rollouts,
                    "depth_bound": depth_bound,
                    "audit_regret": audit_regret(costs, executed),
                }
            )
    summary = {}
    for arm, tolerance, budget in itertools.product(ARMS, args.tolerance, PAIR_BUDGETS):
        cell = [row for row in rows if row["arm"] == arm and row["pair_budget"] == budget]
        certified = [row for row in cell if row["certified_regret"] <= tolerance]
        summary.setdefault(arm, {}).setdefault(str(tolerance), {})[str(budget)] = {
            "certified_states": len(certified),
            "certified_at_prefix": sum(row["executed_depth"] == "prefix" for row in certified),
            "certified_audit_violations": sum(row["audit_regret"] > tolerance for row in certified),
            "mean_bits": sum(row["bits"] for row in cell) / len(cell),
            "mean_unique_rollouts": sum(row["unique_rollouts"] for row in cell) / len(cell),
        }
    args.output.write_text(
        json.dumps(
            {
                "schema": "depth-certificate-v2",
                "state_count": len(states),
                "candidate_count": CANDIDATE_COUNT,
                "state_error": STATE_ERROR,
                "depth_calibration": args.depth_calibration,
                "prefix_bits": args.prefix_bits,
                "full_bits": args.full_bits,
                "summary": summary,
                "rows": rows,
                **(
                    {
                        "state_labels": {
                            str(state): {"task_id": task, "initial_state_index": initial}
                            for state, (task, initial) in labels.items()
                        },
                        "witnesses": {
                            str(state): {
                                "depth_bound": calibrate(states, state),
                                "certification_failures": [
                                    sum(split(costs[option], 0).values())
                                    for option in range(OPTION_COUNT)
                                ],
                                "audit_failures": [
                                    sum(split(costs[option], 1).values())
                                    for option in range(OPTION_COUNT)
                                ],
                                "discordance_executed_fails_rival_succeeds_and_reverse": (
                                    discordance(costs)
                                ),
                                **{
                                    arm: witness(
                                        arm, costs, calibrate(states, state), max(PAIR_BUDGETS)
                                    )
                                    for arm in ("absolute", "unified", "paired_depth")
                                },
                            }
                            for state, costs in sorted(states.items())
                        },
                    }
                    if labels
                    else {}
                ),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
