#!/usr/bin/env python3
"""Print the README's headline table (task success of every-chunk execution on LIBERO) from the recorded results.

OpenVLA-OFT rows are seed 7 with 500 episodes per suite and arm; pi0.5 rows average seeds 7 and 8. A check mark
means the arm passes the registered non-inferiority test against the quantized full code (2-point tolerance,
one-sided exact sign-flip test over task units at level 0.025; pi0.5 pools the 20 task-seed units of both seeds).
The PairGap table counts the states whose certified success-loss bound at the largest rollout budget is at most 0.10,
for the four-candidate bank and the one-candidate bank of a deterministic policy.
Run: python experiments/headline_table.py
"""

import json
from pathlib import Path

RECORDED = Path(__file__).resolve().parents[1] / "results/decision-adaptive-successive-refinement"
SUITES = {"libero_spatial": "Spatial", "libero_object": "Object", "libero_goal": "Goal", "libero_10": "LIBERO-10"}
ROWS = {"native_full": "Native full chunk", "quantized_full": "Quantized full chunk",
        "freq_2": "FPE, k = 2 rows", "freq_4": "FPE, k = 4 rows"}
PI05_ARM = {"native_full": "native", "quantized_full": "freq5", "freq_2": "freq2", "freq_4": "freq4"}


def load(name):
    return json.loads((RECORDED / name).read_text())


def openvla_oft():
    """{(suite, arm): (success %, bits per call or None, passes)} for seed 7."""
    cells = {}
    for name in ("openvla-oft-frequency-truncation-v1.json", "openvla-oft-libero10-every-chunk-partial-v1.json"):
        record = load(name)
        passed = {(c["suite"], c["arm"]): c.get("non_inferior") for c in record["contrasts"]
                  if c["reference"] == "quantized_full"}
        for row in record["summaries"]:
            if row["arm"] in ROWS:
                assert row["episode_count"] == 500
                cells[(row["suite"], row["arm"])] = (row["success_percentage"], row["payload_bits_per_call"],
                                                     passed.get((row["suite"], row["arm"])))
    record = load("openvla-oft-every-chunk-extensions-v1.json")["libero_object"]
    passed = {c["arm"]: c.get("non_inferior") for c in record["contrasts"] if c["reference"] == "quantized_full"}
    for row in record["summaries"]:
        if row["arm"] in ROWS:
            assert row["episode_count"] == 500
            cells[("libero_object", row["arm"])] = (row["success_percentage"], row["payload_bits_per_call"] or None,
                                                    passed.get(row["arm"]))
    return cells


def pi05():
    """{(suite, arm): (mean success % over seeds 7 and 8, fixed-length bits per call, passes)}."""
    seven, eight = load("pi05-every-chunk-v1.json"), load("pi05-every-chunk-seed8-v1.json")
    assert (seven["seed"], eight["seed"]) == (7, 8)
    cells = {}
    for suite in SUITES:
        contrasts = eight["pooled"]["suites"][suite]["contrasts"]
        for arm, key in PI05_ARM.items():
            seeds = [record["suites"][suite]["arms"][key] for record in (seven, eight)]
            assert all(seed["episodes"] == 500 for seed in seeds)
            test = contrasts.get(f"{key}_vs_freq5", {}).get("non_inferior") if arm.startswith("freq") else None
            cells[(suite, arm)] = (sum(seed["success_rate_percent"] for seed in seeds) / 2,
                                   seeds[0].get("fixed_length_bits_per_call"), test)
    return cells


def table(title, cells, full_bits):
    lines = [f"| {title} | Bits/call | " + " | ".join(SUITES.values()) + " |",
             "|---|---:|" + "---:|" * len(SUITES)]
    for arm, label in ROWS.items():
        bits = {cells[(suite, arm)][1] for suite in SUITES if (suite, arm) in cells} - {None}
        bits_cell = f"{int(bits.pop()):,}" if len(bits) == 1 else f"{full_bits:,}"
        success = []
        for suite in SUITES:
            value, _, passed = cells[(suite, arm)]
            success.append(f"{value:.1f}" + (" ✓" if passed and arm.startswith("freq") else ""))
        lines.append(f"| {label} | {bits_cell} | " + " | ".join(success) + " |")
    return "\n".join(lines)


PANELS = (("LaRA-VLA", "depth-certificate-v1.json", "depth-certificate-shared-seed-k1-v1.json"),
          ("Flex-pi LIBERO-10", "depth-certificate-flexpi-libero10-v1.json", "depth-certificate-flexpi-libero10-k1-v1.json"),
          ("Gaussian OpenVLA-OFT Goal", "depth-certificate-openvla-oft-relational-full-v1.json",
           "depth-certificate-openvla-oft-relational-full-k1-v1.json"))


def certified(record, arm, tolerance=0.10):
    """(certified states, states) at the largest pair budget of the rule."""
    budget = max(row["pair_budget"] for row in record["rows"] if row["arm"] == arm)
    bounds = [row for row in record["rows"] if row["arm"] == arm and row["pair_budget"] == budget]
    return sum(row["certified_regret"] <= tolerance for row in bounds), len(bounds)


def pairgap():
    lines = ["| Rule, bank | " + " | ".join(f"{name} ({{}} states)" for name, _, _ in PANELS) + " |",
             "|---|" + "---:|" * len(PANELS)]
    records = [(load(four), load(one)) for _, four, one in PANELS]
    lines[0] = lines[0].format(*(certified(four, "unified")[1] for four, _ in records))
    for bank, index in (("four candidates", 0), ("one candidate", 1)):
        for arm, rule in (("absolute", "Absolute bound"), ("unified", "PairGap")):
            cells = [str(certified(pair[index], arm)[0]) for pair in records]
            lines.append(f"| {rule}, {bank} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    print(table("OpenVLA-OFT, seed 7", openvla_oft(), 1328))
    print()
    print(table("pi0.5, seeds 7 and 8", pi05(), 1112))
    print()
    print(pairgap())
