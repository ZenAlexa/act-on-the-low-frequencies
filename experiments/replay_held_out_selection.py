#!/usr/bin/env python3
"""Replay fresh-seed selection rules on the Flex-pi panel and score them on held-out seeds."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import statistics
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

from fresh_baselines import collect_fresh_baseline
from pairgap import RolloutOutcome, collect_fresh_pairs

OPTION_COUNT = 8
LEVELS = ("prefix", "full")
PAIRS = ((0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (0, 4), (0, 6))
PAIRED_PARTNERS = (1, 0, 0, 2, 0, 4, 0, 6)
BASELINE_RULES = (
    "lucb",
    "ugape",
    "successive_elimination",
    "sequential_halving",
    "grad",
    "varde",
)
COST_UPPER = Fraction(101, 100)
BIT_PRICE = Fraction(5, 10**8)
EPSILON = Fraction(1, 100)
DELTA = Fraction(1, 20)


def option_index(candidate: int, level: str) -> int:
    return 2 * candidate + LEVELS.index(level)


def load_outcome_matrix(paths: list[Path]) -> dict:
    states: dict = defaultdict(lambda: {"cost": defaultdict(list), "success": defaultdict(list)})
    bits: dict = {}
    for path in sorted(paths):
        for root in json.loads(path.read_text())["results"]["root_records"]:
            key = (root["suite"], root["task_id"], root["initial_state_index"])
            for candidate in root["candidates"]:
                for level in LEVELS:
                    option = option_index(candidate["candidate_index"], level)
                    bits[key, option] = candidate[level]["cumulative_bits"]
                    for sample in candidate[level]["population"]:
                        states[key]["cost"][option].append(sample["physical_cost"])
                        states[key]["success"][option].append(bool(sample["success"]))
    for key, record in states.items():
        record["charges"] = [BIT_PRICE * bits[key, option] for option in range(OPTION_COUNT)]
    return dict(states)


def paired_plug_in_choice(edges, charges) -> int:
    potential = {0: 0.0}
    frontier = [0]
    measured = {
        (edge.source, edge.target): float(edge.mean_difference)
        for edge in edges
        if edge.mean_difference is not None
    }
    while frontier:
        source = frontier.pop()
        for (left, right), difference in measured.items():
            for start, end, sign in ((left, right, 1.0), (right, left, -1.0)):
                if start == source and end not in potential:
                    potential[end] = potential[start] + sign * difference
                    frontier.append(end)
    return min(
        potential,
        key=lambda option: (potential[option] + float(charges[option] - charges[0]), option),
    )


def paired_lower_confidence(differences: list[float]) -> float:
    count = len(differences)
    if count < 2:
        return -float(COST_UPPER)
    spread = statistics.variance(differences)
    envelope = max(abs(value) for value in differences)
    logarithm = math.log(1 / float(DELTA))
    return (
        statistics.fmean(differences)
        - math.sqrt(2 * spread * logarithm / count)
        - 3 * envelope * logarithm / count
    )


def gap_driven_paired_choice(record: dict, draw_seed, budget: int, *, paired: bool) -> int:
    charges = [float(charge) for charge in record["charges"]]
    observations: dict[int, dict[int, float]] = {option: {} for option in range(OPTION_COUNT)}
    draw_index = 0

    def observe(option: int, index: int) -> None:
        observations[option][index] = record["cost"][option][draw_seed(index)] + charges[option]

    for option in range(OPTION_COUNT):
        observe(option, draw_index)
    draw_index += 1
    spent = OPTION_COUNT
    while spent + 2 <= budget:
        means = {
            option: statistics.fmean(values.values()) for option, values in observations.items()
        }
        incumbent = min(means, key=lambda option: (means[option], option))

        def rival_bound(rival: int, incumbent: int = incumbent) -> float:
            shared = sorted(set(observations[rival]) & set(observations[incumbent]))
            return paired_lower_confidence(
                [observations[rival][index] - observations[incumbent][index] for index in shared]
            )

        rival = min(
            (option for option in range(OPTION_COUNT) if option != incumbent), key=rival_bound
        )
        observe(incumbent, draw_index)
        observe(rival, draw_index if paired else draw_index + 1)
        draw_index += 1 if paired else 2
        spent += 2
    means = {option: statistics.fmean(values.values()) for option, values in observations.items()}
    return min(means, key=lambda option: (means[option], option))


def paired_elimination_choice(record: dict, draw_seed, budget: int, *, paired: bool) -> int:
    charges = [float(charge) for charge in record["charges"]]
    samples: dict[int, list[float]] = {option: [] for option in range(OPTION_COUNT)}
    survivors = list(range(OPTION_COUNT))
    spent = 0
    round_index = 0
    logarithm = math.log(OPTION_COUNT * OPTION_COUNT * budget / float(DELTA))
    while spent + len(survivors) <= budget and len(survivors) > 1:
        for position, option in enumerate(survivors):
            index = round_index if paired else round_index * OPTION_COUNT + position
            samples[option].append(record["cost"][option][draw_seed(index)] + charges[option])
        spent += len(survivors)
        round_index += 1
        if round_index < 2:
            continue
        count = round_index
        distance = {
            (left, right): statistics.fmean(samples[right][-count:])
            - statistics.fmean(samples[left][-count:])
            + math.sqrt(
                2
                * (
                    statistics.variance(
                        [
                            b - a
                            for a, b in zip(
                                samples[left][-count:], samples[right][-count:], strict=True
                            )
                        ]
                    )
                    if paired
                    else statistics.variance(samples[left][-count:])
                    + statistics.variance(samples[right][-count:])
                )
                * logarithm
                / count
            )
            for left in survivors
            for right in survivors
            if left != right
        }
        for middle in survivors:
            for left in survivors:
                for right in survivors:
                    if len({left, middle, right}) == 3:
                        through = distance[left, middle] + distance[middle, right]
                        if through < distance[left, right]:
                            distance[left, right] = through
        survivors = [
            option
            for option in survivors
            if all(distance[option, other] >= 0 for other in survivors if other != option)
        ]
    means = {option: statistics.fmean(samples[option]) for option in survivors if samples[option]}
    return min(means, key=lambda option: (means[option], option)) if means else 0


def replay_rule(record: dict, acquisition_seeds: list[int], rule: str, budget: int, rng) -> int:
    if rule == "first_candidate" or budget == 0:
        return 0
    draws: list[int] = []

    def draw_seed(index: int) -> int:
        while len(draws) <= index:
            draws.append(rng.choice(acquisition_seeds))
        return draws[index]

    def sample_cost(option: int, seed: int) -> RolloutOutcome:
        return RolloutOutcome(Fraction(str(record["cost"][option][seed])))

    common = {
        "charges": record["charges"],
        "cost_upper": COST_UPPER,
        "delta": DELTA,
        "physical_query_budget": budget,
    }
    if rule in ("paired_elimination", "unpaired_elimination"):
        return paired_elimination_choice(
            record, draw_seed, budget, paired=rule == "paired_elimination"
        )
    if rule in ("pairgap_paired_gap", "pairgap_unpaired_gap"):
        return gap_driven_paired_choice(
            record, draw_seed, budget, paired=rule == "pairgap_paired_gap"
        )
    if rule == "uniform":
        totals = defaultdict(list)
        for index in range(budget):
            option = index % OPTION_COUNT
            totals[option].append(
                record["cost"][option][draw_seed(index // OPTION_COUNT)]
                + float(record["charges"][option])
            )
        return min(totals, key=lambda option: (statistics.fmean(totals[option]), option))
    if rule in ("pairgap_witness", "pairgap_transport"):
        result = collect_fresh_pairs(
            sample_cost, draw_seed, pairs=PAIRS, allocation="witness", epsilon=EPSILON, **common
        )
        if rule == "pairgap_transport":
            return paired_plug_in_choice(result.edges, record["charges"])
    else:
        result = collect_fresh_baseline(
            sample_cost, draw_seed, method=rule, paired_partners=PAIRED_PARTNERS, **common
        )
    return result.recommended_arm if result.recommended_arm is not None else 0


def same_seed_dependence(states: dict) -> dict:
    correlations = []
    variance_ratios = []
    for record in states.values():
        for left, right in itertools.combinations(range(OPTION_COUNT), 2):
            first, second = record["cost"][left], record["cost"][right]
            marginal = statistics.pvariance(first) + statistics.pvariance(second)
            difference = statistics.pvariance([b - a for a, b in zip(first, second, strict=True)])
            if marginal > 0:
                variance_ratios.append(difference / marginal)
            if statistics.pvariance(first) > 0 and statistics.pvariance(second) > 0:
                correlations.append(statistics.correlation(first, second))
    return {
        "option_pairs": len(states) * OPTION_COUNT * (OPTION_COUNT - 1) // 2,
        "correlation_median": statistics.median(correlations),
        "correlation_deciles": statistics.quantiles(correlations, n=10),
        "paired_variance_ratio_median": statistics.median(variance_ratios),
        "paired_variance_ratio_deciles": statistics.quantiles(variance_ratios, n=10),
        "paired_variance_ratio_below_half": sum(ratio < 0.5 for ratio in variance_ratios)
        / len(variance_ratios),
        "paired_variance_ratios": sorted(variance_ratios),
    }


def replay(states: dict, rules: list[str], budgets: list[int], splits: int, seed: int) -> dict:
    rng = random.Random(seed)
    per_state: dict = defaultdict(lambda: defaultdict(list))
    for key in sorted(states):
        record = states[key]
        seed_count = len(record["cost"][0])
        for _ in range(splits):
            order = list(range(seed_count))
            rng.shuffle(order)
            acquisition, held_out = order[: seed_count // 2], order[seed_count // 2 :]
            for rule in rules:
                for budget in [0] if rule == "first_candidate" else budgets:
                    option = replay_rule(record, acquisition, rule, budget, rng)
                    per_state[rule, budget][key].append(
                        (
                            statistics.fmean(record["cost"][option][index] for index in held_out),
                            statistics.fmean(
                                record["success"][option][index] for index in held_out
                            ),
                        )
                    )
    summaries = []
    control = per_state["first_candidate", 0]
    for (rule, budget), rows in sorted(per_state.items()):
        state_cost = {
            key: statistics.fmean(row[0] for row in values) for key, values in rows.items()
        }
        state_success = {
            key: statistics.fmean(row[1] for row in values) for key, values in rows.items()
        }
        control_cost = {
            key: statistics.fmean(row[0] for row in values) for key, values in control.items()
        }
        differences = [state_cost[key] - control_cost[key] for key in state_cost]
        summaries.append(
            {
                "rule": rule,
                "budget": budget,
                "held_out_cost": statistics.fmean(state_cost.values()),
                "held_out_success": statistics.fmean(state_success.values()),
                "cost_difference_to_first_candidate": statistics.fmean(differences),
                "states_lower_cost_than_first_candidate": sum(value < 0 for value in differences),
                "states_higher_cost_than_first_candidate": sum(value > 0 for value in differences),
            }
        )
    return {
        "schema": "held-out-selection-replay-v1",
        "state_count": len(states),
        "splits_per_state": splits,
        "fresh_seeds_per_state_range": [
            min(len(record["cost"][0]) for record in states.values()),
            max(len(record["cost"][0]) for record in states.values()),
        ],
        "summaries": summaries,
        "same_seed_dependence": same_seed_dependence(states),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outcomes", type=Path, action="append", required=True)
    parser.add_argument("--rule", action="append", required=True)
    parser.add_argument("--budget", type=int, action="append", required=True)
    parser.add_argument("--splits", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = replay(
        load_outcome_matrix(args.outcomes), args.rule, args.budget, args.splits, args.seed
    )
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
