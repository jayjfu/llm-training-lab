"""The main figure of the RL scaling study: one constant-rate trunk per configuration, with its short decay branches.

Trunk: dev-subset score at every scored snapshot, drawn as a solid line. Branch: a short segment from the trunk at the branch
step to the branch's final score (the decayed model for that budget), ending in a marker. The x axis is the training step on a
log scale; the zero-shot score of each trunk is a dotted horizontal line.
"""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
SURFACE, INK, SECONDARY_INK, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
TRUNK_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # the categorical slots of the grounding figures
TRUNK_MARKERS = ["o", "s", "^", "D"]  # second encoding, so a trunk is never identified by color alone
CURVE_FILE = "dev_subset4500_curve.jsonl"


def curve(run, metric):
    path = ROOT / "ckpts" / run / CURVE_FILE
    if not path.exists():
        return {}
    return {record["step"]: 100 * record[metric] for record in map(json.loads, open(path)) if metric in record}


def training_hours(run):
    """Cumulative training time in hours after each step, from the logged seconds per step (rollouts and updates, no scoring)."""
    hours, total_seconds = {}, 0.0
    path = ROOT / "ckpts" / run / "metrics.jsonl"
    if path.exists():
        for record in map(json.loads, open(path)):
            total_seconds += record["step_seconds"]
            hours[record["step"]] = total_seconds / 3600
    return hours


def branches(trunk, metric):
    """(branch step, last step, final score) of every scored branch run of a trunk."""
    found = []
    for run_dir in sorted((ROOT / "ckpts").glob(f"{trunk}_branch_step*")):
        if "_decay" in run_dir.name.rsplit("_branch_step", 1)[1]:  # another decay length or shape: compared separately
            continue
        scores = curve(run_dir.name, metric)
        if scores:
            last_step = max(scores)
            branch_hours = training_hours(run_dir.name).get(last_step, 0.0)  # the branch's own time, on top of the trunk's
            found.append((int(run_dir.name.rsplit("_branch_step", 1)[1]), last_step, scores[last_step], branch_hours))
    return sorted(found)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trunks", nargs="+", required=True)  # trunk run names under ckpts/
    parser.add_argument("--labels", nargs="+", help="one legend label per trunk (default: the run name)")
    parser.add_argument("--metric", default="dev_acc@0.5")
    parser.add_argument("--metric_label", default="Dev subset Acc@0.5 (%)")
    parser.add_argument("--title", default="GRPO with more training: constant-rate trunks and their decay branches")
    parser.add_argument("--x_axis", default="steps", choices=["steps", "hours"])  # hours: measured training time on one GPU
    parser.add_argument("--output", default=str(Path(__file__).resolve().parents[1] / "figures/scaling_curves.png"))
    args = parser.parse_args()
    labels = args.labels or args.trunks
    assert len(labels) == len(args.trunks) <= len(TRUNK_COLORS), "one label per trunk, at most four trunks per figure"

    figure, axes = plt.subplots(figsize=(10, 6), facecolor=SURFACE)
    axes.set_facecolor(SURFACE)
    axes.grid(color=GRID, linewidth=0.8)
    axes.set_axisbelow(True)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color(AXIS)
    axes.tick_params(colors=SECONDARY_INK, labelsize=10)
    all_steps = []
    for trunk, label, color, marker in zip(args.trunks, labels, TRUNK_COLORS, TRUNK_MARKERS):
        trunk_scores = curve(trunk, args.metric)
        if not trunk_scores:
            print(f"skip {trunk}: no {CURVE_FILE}")
            continue
        steps = sorted(step for step in trunk_scores if step > 0)
        hours = training_hours(trunk)
        position = (lambda step: hours[step]) if args.x_axis == "hours" else (lambda step: step)
        positions = [position(step) for step in steps]
        all_steps += positions
        if 0 in trunk_scores:
            axes.axhline(trunk_scores[0], color=color, linewidth=1.2, linestyle=":")
        axes.plot(positions, [trunk_scores[step] for step in steps], color=color, linewidth=2, marker=marker, markersize=4,
                  markeredgecolor=SURFACE, markeredgewidth=0.8, label=f"{label}: constant-rate trunk")
        branch_label = f"{label}: after a short decay"
        for branch_step, last_step, score, branch_hours in branches(trunk, args.metric):
            branch_start = position(branch_step)
            branch_end = branch_start + branch_hours if args.x_axis == "hours" else last_step
            last_step = branch_end
            all_steps.append(branch_end)
            if steps[0] <= branch_step <= steps[-1]:  # a branch point between two scored snapshots starts on the trunk line
                trunk_score = float(np.interp(np.log(branch_step), np.log(steps), [trunk_scores[step] for step in steps]))
                axes.plot([branch_start, branch_end], [trunk_score, score], color=color, linewidth=1.6, linestyle="--")
            axes.scatter([last_step], [score], s=110, color=color, marker=marker, edgecolors=INK, linewidths=1.2, zorder=3, label=branch_label)
            axes.annotate(f"{score:.1f}", (last_step, score), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9, color=INK)
            branch_label = None  # one legend entry per trunk
        print(trunk, " ".join(f"{step}:{trunk_scores[step]:.2f}" for step in sorted(trunk_scores)),
              "| branches", " ".join(f"{branch_step}->{score:.2f}" for branch_step, _, score, _ in branches(trunk, args.metric)),
              "| hours", " ".join(f"{step}:{hours[step]:.2f}" for step in (300, 600, 1200, 2400, 4800) if step in hours))
    if not all_steps:
        raise SystemExit("nothing to plot")
    axes.set_xscale("log", base=2)
    candidates = (4 / 60, 8 / 60, 0.25, 0.5, 1, 2, 4, 8, 16, 32) if args.x_axis == "hours" else (75, 150, 300, 600, 1200, 2400, 4800, 9600)
    ticks = [tick for tick in candidates if min(all_steps) / 1.5 <= tick <= max(all_steps) * 1.5]
    axes.set_xticks(ticks)
    if args.x_axis == "hours":
        axes.set_xticklabels([f"{tick:g} h" if tick >= 1 else f"{round(tick * 60):d} min" for tick in ticks])
        axes.set_xlabel("Training time on one RTX 5090 (log scale); dotted line: the zero-shot model", color=SECONDARY_INK, fontsize=11)
    else:
        axes.set_xticklabels([f"{tick:,}" for tick in ticks])
        axes.set_xlabel("Training step (log scale); dotted line: the zero-shot model", color=SECONDARY_INK, fontsize=11)
    axes.set_ylabel(args.metric_label, color=SECONDARY_INK, fontsize=11)
    axes.set_title(args.title, color=INK, fontsize=13, loc="left")
    axes.legend(frameon=False, fontsize=9.5, labelcolor=SECONDARY_INK, loc="lower right", bbox_to_anchor=(1, 0.07))
    figure.tight_layout()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=160, facecolor=SURFACE)
    print("wrote", args.output)


if __name__ == "__main__":
    main()
