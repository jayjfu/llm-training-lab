"""Dev-subset Acc@0.5 at every saved checkpoint, one line per run.

Default: learning rate = color, schedule = line style and marker.
With --labels and --families: family = color, position inside the family = line style and marker; the family "base" is drawn in ink.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
SURFACE, INK, SECONDARY_INK, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
RATE_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # categorical slots, assigned to learning rates in ascending order
SCHEDULE_STYLES = {"cosine": ("-", "o"), "wsd": ("--", "s")}  # second encoding, so identity never rests on color alone


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--curve_file", default="dev_subset4500_curve.jsonl")
    parser.add_argument("--metric", default="dev_acc@0.5")
    parser.add_argument("--title", default="Dev subset Acc@0.5 by learning rate and schedule")
    parser.add_argument("--labels", nargs="+", help="one legend label per run; switches to family coloring")
    parser.add_argument("--families", nargs="+", help="one family name per run; runs of one family share a color")
    parser.add_argument("--output", default=str(Path(__file__).resolve().parents[1] / "figures/dev_curves_lr_schedule.png"))
    args = parser.parse_args()

    runs = []
    for run in args.runs:
        run_dir = ROOT / "ckpts" / run
        curve_path = run_dir / args.curve_file
        if not curve_path.exists():
            print(f"skip {run}: no {args.curve_file}")
            continue
        train_args = yaml.safe_load((run_dir / "run.yaml").read_text())["train"]
        points = sorted((record["step"], 100 * record[args.metric]) for record in map(json.loads, open(curve_path)))
        runs.append({"run": run, "learning_rate": float(train_args["learning_rate"]), "schedule": train_args.get("lr_schedule", "cosine"),
                     "points": points})
    rates = sorted({run["learning_rate"] for run in runs})
    if args.labels:
        assert len(args.labels) == len(args.families) == len(args.runs), "give one label and one family per run"
        label_of, family_of = dict(zip(args.runs, args.labels)), dict(zip(args.runs, args.families))
        colored_families = [family for family in dict.fromkeys(args.families) if family != "base"]
        members_seen = {}
        for run in runs:
            family = family_of[run["run"]]
            position = members_seen.get(family, 0)
            members_seen[family] = position + 1
            run["label"] = label_of[run["run"]]
            run["color"] = INK if family == "base" else RATE_COLORS[colored_families.index(family)]
            run["line_style"], run["marker"] = [("-", "o"), ("--", "s"), (":", "^")][position]
            run["line_width"] = 2.6 if family == "base" else 2
    else:
        runs.sort(key=lambda item: (item["learning_rate"], item["schedule"]))
        for run in runs:
            run["label"] = f"lr {run['learning_rate']:.0e}".replace("e-0", "e-") + f", {run['schedule']}"
            run["color"] = RATE_COLORS[rates.index(run["learning_rate"])]
            run["line_style"], run["marker"] = SCHEDULE_STYLES.get(run["schedule"], ("-", "o"))
            run["line_width"] = 2

    figure, axis = plt.subplots(figsize=(8, 4.8), dpi=160, facecolor=SURFACE)
    axis.set_facecolor(SURFACE)
    for run in runs:
        steps, scores = zip(*run["points"])
        axis.plot(steps, scores, color=run["color"], linestyle=run["line_style"], linewidth=run["line_width"],
                  marker=run["marker"], markersize=6, markeredgecolor=SURFACE, markeredgewidth=1.5, label=run["label"],
                  zorder=3 if run["color"] == INK else 2)
    axis.set_title(args.title, color=INK, fontsize=12, loc="left", pad=12)
    axis.set_xlabel("Training step", color=SECONDARY_INK)
    axis.set_ylabel("Acc@0.5 (%)", color=SECONDARY_INK)
    axis.grid(axis="y", color=GRID, linewidth=1)
    axis.set_axisbelow(True)
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.spines["bottom"].set_color(AXIS)
    axis.tick_params(colors=MUTED, length=0)
    axis.set_xticks(sorted({step for run in runs for step, _ in run["points"]}))
    legend = axis.legend(frameon=False, ncols=2 if args.labels else len(rates), loc="lower right", fontsize=9)
    for text in legend.get_texts():
        text.set_color(SECONDARY_INK)
    figure.tight_layout()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, facecolor=SURFACE)
    print("wrote", args.output)
    for run in runs:
        print(run["run"], " ".join(f"{step}:{score:.2f}" for step, score in run["points"]))


if __name__ == "__main__":
    main()
