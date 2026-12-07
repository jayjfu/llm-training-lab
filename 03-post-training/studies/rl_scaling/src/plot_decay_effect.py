"""What the short decay adds: every 60-step linear branch end against its control (the trunk comparison is printed only).

The control of a branch is 60 more steps at the constant rate from the same trunk state, on the same prompts.
One dot per branch, in three rows: stable 0.8B trunks, the two unstable 0.8B trunks (no KL penalty, LoRA rank 256) and 2B.
The figure shows Acc@0.5 on the dev subset; the dark tick is the mean of a row. The tables of the README (all metrics) are printed.
"""
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
SURFACE, INK, SECONDARY_INK, GRID, AXIS, DOT_COLOR = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7", "#2a78d6"
CURVE_FILE = "dev_subset4500_curve.jsonl"
UNSTABLE = ("kl_beta0", "lora_rank256")  # trunks whose score swings by several points between snapshots
GROUPS = ["Stable 0.8B trunks", "Unstable 0.8B trunks\n(no KL penalty, LoRA rank 256)", "2B trunks"]
METRICS = [("dev_acc@0.5", "Acc@0.5"), ("dev_acc@0.9", "Acc@0.9")]
SAMPLED_METRICS = [("sampled_acc@0.5", "Acc@0.5 at T=1"), ("pass@4", "Pass@4")]
BEST_FILE = "dev_subset4500_best.json"
PHASES = [("150-300", 0, 300), ("600-1,200", 301, 1200), ("2,400-4,800", 1201, 4800)]  # early, middle and late branch points


def curve(run):
    path = ROOT / "ckpts" / run / CURVE_FILE
    return {record["step"]: record for record in map(json.loads, open(path))} if path.exists() else {}


def end_scores(run):
    """Greedy and 4-sample scores of the end of a branch or control ({} when it is not scored with samples)."""
    path = ROOT / "ckpts" / run / BEST_FILE
    return json.load(open(path)) if path.exists() else {}


def branch_gains():
    """One record per branch: its group, branch step, and for each metric the gain over the trunk at the branch point,
    over the next scored trunk snapshot (None at the end of a trunk) and over its control (None when there is no scored control).
    The control's own gain over the trunk is stored too."""
    records = []
    trunks = sorted(path.name for path in (ROOT / "ckpts").glob("scaling_*") if "_branch_step" not in path.name and "_control_step" not in path.name)
    for trunk in trunks:
        trunk_curve = curve(trunk)
        for branch_dir in sorted((ROOT / "ckpts").glob(f"{trunk}_branch_step*")):
            suffix = branch_dir.name.rsplit("_branch_step", 1)[1]
            branch_curve = curve(branch_dir.name)
            if "_" in suffix or not branch_curve or int(suffix) not in trunk_curve:  # other decay shapes, unscored branch points
                continue
            branch_step = int(suffix)
            branch_end = branch_curve[max(branch_curve)]
            later_steps = [step for step in sorted(trunk_curve) if step > branch_step]
            group = GROUPS[2] if "qwen2b" in trunk else GROUPS[1] if any(name in trunk for name in UNSTABLE) else GROUPS[0]
            record = {"trunk": trunk, "group": group, "branch_step": branch_step}
            for metric, _ in METRICS:
                record[metric] = 100 * (branch_end[metric] - trunk_curve[branch_step][metric])
                record[metric + "_next"] = 100 * (branch_end[metric] - trunk_curve[later_steps[0]][metric]) if later_steps else None
            control_end, branch_best = end_scores(f"{trunk}_control_step{suffix}"), end_scores(branch_dir.name)
            has_control = "pass@4" in control_end and "pass@4" in branch_best
            for metric, _ in METRICS + SAMPLED_METRICS:
                record[metric + "_control"] = 100 * (branch_best[metric] - control_end[metric]) if has_control else None
            for metric, _ in METRICS:
                record[metric + "_control_gain"] = 100 * (control_end[metric] - trunk_curve[branch_step][metric]) if has_control else None
            records.append(record)
    return records


def summary(values):
    values = np.array(values)
    return (f"n={len(values)} mean={values.mean():+.2f} se={values.std(ddof=1) / np.sqrt(len(values)):.2f} "
            f"up={int((values > 0.005).sum())} down={int((values < -0.005).sum())}")


def dot_figure(records, key_suffix, title, axis_label, output_name):
    """Dot plot of the Acc@0.5 value record[metric + key_suffix] per branch, one row per group. Other metrics are printed only."""
    figure, panel = plt.subplots(figsize=(9.5, 4.3), facecolor=SURFACE)
    jitter = np.random.default_rng(0)
    for metric, metric_label in METRICS[:1]:
        panel.set_facecolor(SURFACE)
        panel.grid(axis="x", color=GRID, linewidth=0.8)
        panel.set_axisbelow(True)
        for side in ("top", "right", "left"):
            panel.spines[side].set_visible(False)
        panel.spines["bottom"].set_color(AXIS)
        panel.axvline(0, color=AXIS, linewidth=1.2)
        for row, group in enumerate(GROUPS):
            gains = np.array([record[metric + key_suffix] for record in records if record["group"] == group])
            if not len(gains):
                continue
            heights = row + jitter.uniform(-0.2, 0.2, len(gains))
            panel.scatter(gains, heights, s=42, color=DOT_COLOR, alpha=0.75, edgecolors=SURFACE, linewidths=0.8, zorder=2)
            panel.plot([gains.mean()] * 2, [row - 0.34, row + 0.34], color=INK, linewidth=2.2, zorder=3)
            panel.annotate(f"mean {gains.mean():+.2f}", (gains.mean(), row - 0.34), xytext=(0, 4), textcoords="offset points",
                           ha="center", fontsize=9.5, color=INK)
        panel.set_yticks(range(len(GROUPS)))
        panel.set_yticklabels([f"{group}\n{sum(record['group'] == group for record in records)} branches" for group in GROUPS])
        panel.set_ylim(len(GROUPS) - 0.45, -0.7)
        panel.tick_params(colors=SECONDARY_INK, labelsize=10, length=0)
    panel.set_title(title, color=INK, fontsize=12.5, loc="left")
    panel.set_xlabel(axis_label, color=SECONDARY_INK, fontsize=10.5)
    figure.tight_layout()
    output = Path(__file__).resolve().parents[1] / "figures" / output_name
    figure.savefig(output, dpi=160, facecolor=SURFACE)
    plt.close(figure)
    print("wrote", output)


def main():
    records = branch_gains()
    for metric, metric_label in METRICS:
        for group in GROUPS:
            members = [record for record in records if record["group"] == group]
            print(metric_label, group.replace("\n", " "), summary([record[metric] for record in members]),
                  "| against the next trunk snapshot", summary([record[metric + "_next"] for record in members if record[metric + "_next"] is not None]))
        for low, high in ((0, 300), (301, 600), (601, 1200), (1201, 4800)):
            values = [record[metric] for record in records if record["group"] == GROUPS[0] and low <= record["branch_step"] <= high]
            print(metric_label, f"stable 0.8B, branch step {low + 1 if low else 150}-{high}:", summary(values))

    controlled = [record for record in records if record[METRICS[0][0] + "_control"] is not None]
    print(f"\ndecay branch against its constant-rate control: {len(controlled)} of {len(records)} branches have a scored control")
    for group in GROUPS:
        members = [record for record in controlled if record["group"] == group]
        if len(members) < 2:
            continue
        for metric, metric_label in METRICS:
            print(metric_label, group.replace("\n", " "), "| decay over trunk", summary([record[metric] for record in members]),
                  "| control over trunk", summary([record[metric + "_control_gain"] for record in members]),
                  "| decay over control", summary([record[metric + "_control"] for record in members]))
        for metric, metric_label in SAMPLED_METRICS:
            print(metric_label, group.replace("\n", " "), "| decay over control", summary([record[metric + "_control"] for record in members]))

    print("\ndecay branch against its control by training phase, stable 0.8B trunks")
    for label, low, high in PHASES:
        members = [record for record in controlled if record["group"] == GROUPS[0] and low <= record["branch_step"] <= high]
        for metric, metric_label in METRICS:
            print(f"branch step {label}", metric_label, "| control over trunk", summary([record[metric + "_control_gain"] for record in members]),
                  "| decay over control", summary([record[metric + "_control"] for record in members]))
        for metric, metric_label in SAMPLED_METRICS:
            print(f"branch step {label}", metric_label, "| decay over control", summary([record[metric + "_control"] for record in members]))

    if controlled:
        dot_figure(controlled, "_control", "60 steps with decay against 60 steps at the constant rate (tick: mean of the row)",
                   "Decay branch end minus control end, dev subset Acc@0.5 (points)", "decay_against_control.png")


if __name__ == "__main__":
    main()
