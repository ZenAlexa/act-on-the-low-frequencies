#!/usr/bin/env python3
import json

import numpy as np
from matplotlib.lines import Line2D
from style import BLUE, GREEN, INK, PAPER_WIDTH, RESULTS, TITLE_PT, configure, new_figure, save

REFINEMENT = RESULTS / "decision-adaptive-successive-refinement"
GEOMETRY = REFINEMENT / "openvla-oft-spectral-geometry-v1.json"
OUTCOMES = REFINEMENT / "openvla-oft-frequency-truncation-v1.json"
SUITES = (("libero_spatial", "Spatial"), ("libero_goal", "Goal"))
DEPTHS = ((2, BLUE, "o", -0.12), (4, GREEN, "s", 0.12))


def main():
    geometry = json.loads(GEOMETRY.read_text())
    outcomes = json.loads(OUTCOMES.read_text())
    contrasts = {
        (row["suite"], int(row["arm"].split("_")[1])): row
        for row in outcomes["contrasts"]
        if row["reference"] == "quantized_full"
    }
    configure()
    fig = new_figure((PAPER_WIDTH, 3.9))
    axes = fig.subplots(2, 2, sharex=True)
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.13, top=0.84, hspace=0.43, wspace=0.30)
    tasks = np.arange(10)
    for column, (suite, name) in enumerate(SUITES):
        evidence = geometry["suites"][suite]
        if evidence["summary"]["episodes"] != 500 or len(evidence["tasks"]) != 10:
            raise ValueError("Expected all 500 quantized-full episodes for each suite")
        for depth, color, marker, offset in DEPTHS:
            residual = []
            for task in tasks:
                energy = np.asarray(
                    evidence["tasks"][str(task)]["quantized_energy_by_frequency_axis"]
                )[:, :6]
                residual.append(100 * energy[depth:].sum() / energy.sum())
            difference = contrasts[suite, depth]["task_success_differences_points"]
            if len(difference) != len(tasks):
                raise ValueError("Task success coordinates differ from the geometry panel")
            for axis, values in zip(axes[:, column], (residual, difference), strict=True):
                axis.scatter(tasks + offset, values, color=color, marker=marker, s=48, zorder=3)
        axes[0, column].set(
            yscale="log",
            ylim=(0.001, 2),
            yticks=[0.001, 0.01, 0.1, 1],
            yticklabels=["0.001", "0.01", "0.1", "1"],
        )
        axes[1, column].set(ylim=(-7, 3), yticks=[-6, -4, -2, 0, 2], xlabel="Official task ID")
        axes[1, column].axhline(0, color=INK, linewidth=1.1, zorder=1)
        for row, descriptor in enumerate(("Omitted energy", "Success change")):
            axis = axes[row, column]
            axis.set_title(
                f"({chr(65 + 2 * row + column)}) {name}: {descriptor.lower()}",
                loc="left",
                fontsize=TITLE_PT,
                pad=12,
            )
            axis.set(xticks=tasks, xlim=(-0.6, 9.6))
            axis.grid(axis="y", linewidth=0.7, alpha=0.65)
            axis.tick_params(which="minor", left=False)
    axes[0, 0].set_ylabel("Omitted six-axis energy (%)")
    axes[1, 0].set_ylabel("Success change (pp)")
    fig.legend(
        handles=[
            Line2D([0], [0], color=color, marker=marker, linestyle="none", label=f"{depth} rows")
            for depth, color, marker, _ in DEPTHS
        ],
        loc="upper center",
        ncol=2,
        bbox_to_anchor=(0.55, 0.99),
    )
    save(fig, "spectral-tasks")


if __name__ == "__main__":
    main()
