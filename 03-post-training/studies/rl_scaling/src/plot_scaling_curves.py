"""Curves of the RL scaling study: dev-subset Acc@0.5 of one constant-rate trunk per configuration.

Trunk: the score at every scored snapshot, drawn as a solid line, with the last score written at its end. The x axis is the
training step on a log scale. The score of each start model before RL is a dotted horizontal line.
With --branches, the 60-step decay branch from each kept trunk state is drawn too: a dashed segment from the trunk at the
branch step to the branch end, which is a large marker with its score.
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
TRUNK_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8a63d2", "#d6569a"]  # fixed order: the first trunk is always blue
TRUNK_MARKERS = ["o", "s", "^", "D", "v", "P"]  # second encoding, so a trunk is never identified by color alone
CURVE_FILE = "dev_subset4500_curve.jsonl"


def curve(run, metric):
    path = ROOT / "ckpts" / run / CURVE_FILE
    if not path.exists():
        return {}
    return {record["step"]: 100 * record[metric] for record in map(json.loads, open(path)) if metric in record}


def branches(trunk, metric):
    """(branch step, last step, final score) of every scored 60-step linear decay branch of a trunk."""
    found = []
    for run_dir in sorted((ROOT / "ckpts").glob(f"{trunk}_branch_step*")):
        suffix = run_dir.name.rsplit("_branch_step", 1)[1]
        scores = curve(run_dir.name, metric)
        if "_" in suffix or not scores:  # another decay length or shape: compared separately
            continue
        found.append((int(suffix), max(scores), scores[max(scores)]))
    return sorted(found)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trunks", nargs="+", required=True)  # trunk run names under ckpts/
    parser.add_argument("--labels", nargs="+", help="one legend label per trunk (default: the run name)")
    parser.add_argument("--start_steps", nargs="+", type=int, help="per trunk: steps already trained before its step 0 (default: 0)")
    parser.add_argument("--branches", action="store_true", help="also draw the 60-step decay branch from each kept trunk state")
    parser.add_argument("--metric", default="dev_acc@0.5")
    parser.add_argument("--metric_label", default="Dev subset Acc@0.5 (%)")
    parser.add_argument("--title", default="GRPO with more training: constant-rate trunks")
    parser.add_argument("--output", default=str(Path(__file__).resolve().parents[1] / "figures/scaling_curves.png"))
    args = parser.parse_args()
    labels = args.labels or args.trunks
    start_steps = args.start_steps or [0] * len(args.trunks)
    assert len(labels) == len(start_steps) == len(args.trunks) <= len(TRUNK_COLORS), "one label and start step per trunk, at most six trunks"

    figure, axes = plt.subplots(figsize=(10, 6), facecolor=SURFACE)
    axes.set_facecolor(SURFACE)
    axes.grid(color=GRID, linewidth=0.8)
    axes.set_axisbelow(True)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color(AXIS)
    axes.tick_params(colors=SECONDARY_INK, labelsize=10)
    all_steps, end_labels = [], []  # end_labels: (x position, score) of the last snapshot of each trunk
    zero_shot_scores = set()
    for trunk, label, start_step, color, marker in zip(args.trunks, labels, start_steps, TRUNK_COLORS, TRUNK_MARKERS):
        trunk_scores = curve(trunk, args.metric)
        if not trunk_scores:
            print(f"skip {trunk}: no {CURVE_FILE}")
            continue
        steps = sorted(step for step in trunk_scores if step > 0)
        positions = [start_step + step for step in steps]
        all_steps += positions
        if 0 in trunk_scores and start_step == 0 and round(trunk_scores[0], 2) not in zero_shot_scores:
            zero_shot_scores.add(round(trunk_scores[0], 2))  # trunks from the same start model share one dotted line
            axes.axhline(trunk_scores[0], color=color if len(args.trunks) <= 2 else MUTED, linewidth=1.2, linestyle=":")
        axes.plot(positions, [trunk_scores[step] for step in steps], color=color, linewidth=2, marker=marker, markersize=4,
                  markeredgecolor=SURFACE, markeredgewidth=0.8, label=f"{label}: constant-rate trunk" if args.branches else label)
        if args.branches:
            branch_label = f"{label}: after a 60-step decay"
            for branch_step, last_step, score in branches(trunk, args.metric):
                all_steps.append(start_step + last_step)
                if steps[0] <= branch_step <= steps[-1]:  # a branch point between two scored snapshots starts on the trunk line
                    trunk_score = float(np.interp(np.log(branch_step), np.log(steps), [trunk_scores[step] for step in steps]))
                    axes.plot([start_step + branch_step, start_step + last_step], [trunk_score, score], color=color, linewidth=1.6, linestyle="--")
                axes.scatter([start_step + last_step], [score], s=110, color=color, marker=marker, edgecolors=INK, linewidths=1.2, zorder=3, label=branch_label)
                axes.annotate(f"{score:.1f}", (start_step + last_step, score), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9, color=INK)
                branch_label = None  # one legend entry per trunk
        else:
            end_labels.append((positions[-1], trunk_scores[steps[-1]]))
        print(trunk, " ".join(f"{step}:{trunk_scores[step]:.2f}" for step in sorted(trunk_scores)))
    if not all_steps:
        raise SystemExit("nothing to plot")
    minimum_gap = 0.035 * (axes.get_ylim()[1] - axes.get_ylim()[0])  # labels of trunks that end at the same place are spread apart
    label_heights = {}
    for end_position in sorted({end_position for end_position, _ in end_labels}):
        previous_height = None
        for score in sorted(score for position, score in end_labels if position == end_position):
            height = score if previous_height is None else max(score, previous_height + minimum_gap)
            label_heights[(end_position, score)] = previous_height = height
    for end_position, score in end_labels:
        axes.annotate(f"{score:.1f}", (end_position, label_heights[(end_position, score)]), xytext=(7, 0), textcoords="offset points",
                      va="center", fontsize=9.5, color=INK)
    axes.set_xscale("log", base=2)
    ticks = [tick for tick in (75, 150, 300, 600, 1200, 2400, 4800, 9600) if min(all_steps) / 1.5 <= tick <= max(all_steps) * 1.5]
    axes.set_xticks(ticks)
    axes.set_xticklabels([f"{tick:,}" for tick in ticks])
    axes.set_xlabel("Training step (log scale); dotted line: the start model before RL", color=SECONDARY_INK, fontsize=11)
    axes.set_ylabel(args.metric_label, color=SECONDARY_INK, fontsize=11)
    axes.set_title(args.title, color=INK, fontsize=13, loc="left")
    axes.legend(frameon=False, fontsize=9.5, labelcolor=SECONDARY_INK, loc="lower right", bbox_to_anchor=(1, 0.07),
                **({} if args.branches else {"title": "Constant-rate trunk", "title_fontsize": 9.5}))
    figure.tight_layout()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=160, facecolor=SURFACE)
    print("wrote", args.output)


if __name__ == "__main__":
    main()
