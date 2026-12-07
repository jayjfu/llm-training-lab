"""All Qwen3.5-0.8B experiments of the RL scaling study in one figure: training efficiency and ceiling of every recipe.

One row per trunk. Each marker is the windowed dev-subset Acc@0.5 (mean of the last three trunk snapshots) at a budget of
rollout samples: 300, 2,400 and 4,800 base steps (16 prompts x 8 samples per step). A 32-prompt trunk reaches a budget in
half the steps. The leftmost marker of a row shows efficiency, the rightmost its ceiling so far. Vertical lines: the base
recipe at 2,400 and 4,800 base steps.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from budget_scores import snapshots, windowed  # noqa: E402
from plot_scaling_curves import AXIS, GRID, INK, MUTED, SECONDARY_INK, SURFACE  # noqa: E402

BASE = "scaling_qwen0.8b_grpo_lr1e-5"
BUDGET_COLORS = {300: "#a9c9ef", 2400: "#2a78d6", 4800: "#12427c"}  # one hue, light to dark with more rollout samples
BUDGET_MARKERS = {300: "o", 2400: "s", 4800: "D"}
# (group, label, run, steps per base step, steps trained before its step 0)
ROWS = [
    ("", "Base recipe", BASE, 1.0, 0),
    ("Stability and efficiency", "Learning rate 2e-5", "scaling_qwen0.8b_grpo_lr2e-5", 1.0, 0),
    ("Stability and efficiency", "LoRA rank 256", BASE + "_lora_rank256", 1.0, 0),
    ("Stability and efficiency", "No KL penalty", BASE + "_kl_beta0", 1.0, 0),
    ("Stability and efficiency", "KL-reference reset at step 2,400", BASE + "_kl_reset_step2400", 1.0, 2400),
    ("Stability and efficiency", "SFT start", "scaling_qwen0.8b_sft_then_grpo_lr1e-5", 1.0, 0),
    ("Raising the ceiling", "32 prompts per step", BASE + "_prompts32", 0.5, 0),
    ("Raising the ceiling", "Rollouts at temperature 1.2", BASE + "_temperature1.2", 1.0, 0),
    ("Raising the ceiling", "Group revision", BASE + "_group_revision", 1.0, 0),
    ("Raising the ceiling", "No std scaling", BASE + "_no_std_scaling", 1.0, 0),
    ("Combination", "32 prompts per step + group revision", BASE + "_prompts32_group_revision", 0.5, 0),
]


def main():
    figure, axes = plt.subplots(figsize=(10, 6.8), facecolor=SURFACE)
    axes.set_facecolor(SURFACE)
    axes.grid(axis="x", color=GRID, linewidth=0.8)
    axes.set_axisbelow(True)
    for side in ("top", "right", "left"):
        axes.spines[side].set_visible(False)
    axes.spines["bottom"].set_color(AXIS)
    base_snapshots = snapshots(BASE)
    for budget in (2400, 4800):
        axes.axvline(windowed(base_snapshots, budget, "dev_acc@0.5"), color=BUDGET_COLORS[budget], linewidth=1.2, linestyle=":", zorder=1)
    row_labels, row_heights, height, previous_group, labelled = [], [], 0.0, "", set()
    for group, label, run, steps_per_base_step, start_step in ROWS:
        if group != previous_group:
            height += 0.75  # a gap and a heading before each group
            axes.text(-0.01, height - 0.62, group, transform=axes.get_yaxis_transform(), ha="right", va="center", fontsize=10, color=MUTED, style="italic")
            previous_group = group
        run_snapshots = snapshots(run)
        points = []
        for budget in BUDGET_COLORS:
            step = int(budget * steps_per_base_step) - start_step
            if step in run_snapshots and step > 0:
                points.append((budget, windowed(run_snapshots, step, "dev_acc@0.5")))
        axes.plot([score for _, score in points], [height] * len(points), color=AXIS, linewidth=2.2, zorder=2)
        for budget, score in points:
            axes.scatter([score], [height], s=95, color=BUDGET_COLORS[budget], marker=BUDGET_MARKERS[budget], edgecolors=SURFACE, linewidths=1.2, zorder=3,
                         label=None if budget in labelled else f"{budget:,} base steps of rollout samples")
            labelled.add(budget)
        best_budget, best_score = max(points, key=lambda point: point[1])
        axes.annotate(f"{best_score:.1f}", (max(score for _, score in points), height), xytext=(9, 0), textcoords="offset points", va="center", fontsize=9.5, color=INK)
        print(f"{label}: " + "  ".join(f"{budget}: {score:.2f}" for budget, score in points))
        row_labels.append(label)
        row_heights.append(height)
        height += 1.0
    axes.set_yticks(row_heights)
    axes.set_yticklabels(row_labels)
    axes.set_ylim(height - 0.4, -0.2)
    axes.tick_params(colors=SECONDARY_INK, labelsize=10, length=0)
    axes.set_xlabel("Dev subset Acc@0.5 (%), windowed; dotted lines: the base recipe at 2,400 and 4,800 base steps", color=SECONDARY_INK, fontsize=10.5)
    axes.set_title("Every recipe on Qwen3.5-0.8B: early score and ceiling", color=INK, fontsize=13, loc="left")
    axes.legend(frameon=False, fontsize=9.5, labelcolor=SECONDARY_INK, loc="upper center", bbox_to_anchor=(0.3, -0.1), ncol=3, columnspacing=1.2, handletextpad=0.3)
    figure.tight_layout()
    output = Path(__file__).resolve().parents[1] / "figures/recipe_overview.png"
    figure.savefig(output, dpi=160, facecolor=SURFACE)
    print("wrote", output)


if __name__ == "__main__":
    main()
