"""Fit, extrapolate and verify: the compute-performance curve of each trunk, after Figure 1 of "The Art of Scaling
Reinforcement Learning Compute for LLMs".

The saturating curve of that paper, with the training step as compute:

    score(step) = start + (asymptote - start) / (1 + (midpoint_step / step) ** exponent)

`start` is the zero-shot score and stays fixed. The three free parameters are fitted on the trunk snapshots up to
`--fit_max_step`. The fitted part is a solid line, the extrapolation a dashed line, and the later trunk snapshots are
drawn as crosses that the fit never saw.
"""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
from scipy.optimize import curve_fit

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from plot_scaling_curves import AXIS, GRID, INK, SECONDARY_INK, SURFACE, TRUNK_COLORS, TRUNK_MARKERS, curve  # noqa: E402


def saturating_curve(step, asymptote, exponent, midpoint_step, start):
    return start + (asymptote - start) / (1 + (midpoint_step / step) ** exponent)


def fit_trunk(fit_steps, fit_scores, start):
    """Least squares for (asymptote, exponent, midpoint step), with the start score fixed."""
    lower_bounds = [max(fit_scores) - 1.0, 0.05, 1.0]
    upper_bounds = [100.0, 5.0, 1.0e6]
    initial_guess = [min(max(fit_scores) + 1.0, 99.0), 0.5, 100.0]
    parameters, _ = curve_fit(lambda step, asymptote, exponent, midpoint_step: saturating_curve(step, asymptote, exponent, midpoint_step, start),
                              np.asarray(fit_steps, dtype=float), np.asarray(fit_scores), p0=initial_guess,
                              bounds=(lower_bounds, upper_bounds), maxfev=20000)
    return parameters


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trunks", nargs="+", required=True)  # trunk run names under ckpts/
    parser.add_argument("--labels", nargs="+", help="one legend label per trunk (default: the run name)")
    parser.add_argument("--metric", default="dev_acc@0.5")
    parser.add_argument("--metric_label", default="Dev subset Acc@0.5 (%)")
    parser.add_argument("--title", default="GRPO scaling curves: fitted to 2,400 steps, extrapolated, and verified by longer training")
    parser.add_argument("--fit_max_step", type=int, default=2400)  # snapshots up to this step are fitted, later ones verify
    parser.add_argument("--extrapolate_to_step", type=int, default=9600)
    parser.add_argument("--verification_steps", type=int, nargs="+", default=[4800])  # printed with their prediction error
    parser.add_argument("--output", default=str(Path(__file__).resolve().parents[1] / "figures/scaling_fit.png"))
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
    first_step = None
    for trunk, label, color, marker in zip(args.trunks, labels, TRUNK_COLORS, TRUNK_MARKERS):
        scores = curve(trunk, args.metric)
        start = scores[0]
        fit_steps = sorted(step for step in scores if 0 < step <= args.fit_max_step)
        later_steps = sorted(step for step in scores if step > args.fit_max_step)
        fit_scores = [scores[step] for step in fit_steps]
        asymptote, exponent, midpoint_step = fit_trunk(fit_steps, fit_scores, start)

        def predict(step):
            return saturating_curve(np.asarray(step, dtype=float), asymptote, exponent, midpoint_step, start)

        first_step = min(fit_steps[0], first_step or fit_steps[0])
        fitted_range = np.geomspace(fit_steps[0], args.fit_max_step, 200)
        extrapolated_range = np.geomspace(args.fit_max_step, args.extrapolate_to_step, 200)
        axes.axhline(start, color=color, linewidth=1.2, linestyle=":")
        axes.plot(fitted_range, predict(fitted_range), color=color, linewidth=2.2, label=f"{label}: fitted curve")
        axes.plot(extrapolated_range, predict(extrapolated_range), color=color, linewidth=2.2, linestyle="--", label=f"{label}: extrapolated curve")
        axes.scatter(fit_steps, fit_scores, s=42, color=color, marker=marker, edgecolors=SURFACE, linewidths=0.8, zorder=3,
                     label=f"{label}: training points used for the fit")
        axes.scatter(later_steps, [scores[step] for step in later_steps], s=95, color=color, marker="X", edgecolors=INK, linewidths=1.0,
                     zorder=4, label=f"{label}: longer training, not used for the fit")
        axes.annotate(f"asymptote {asymptote:.1f}", (args.extrapolate_to_step, float(predict(args.extrapolate_to_step))), xytext=(-4, 9),
                      textcoords="offset points", ha="right", fontsize=9.5, color=INK)
        fit_error = float(np.mean(np.abs(predict(fit_steps) - fit_scores)))
        later_error = float(np.mean(np.abs(predict(later_steps) - [scores[step] for step in later_steps]))) if later_steps else float("nan")
        print(f"{trunk}: start {start:.2f} asymptote {asymptote:.2f} exponent {exponent:.3f} midpoint_step {midpoint_step:.1f}"
              f" | mean abs error: fit {fit_error:.2f}, later snapshots {later_error:.2f}")
        for step in args.verification_steps:
            if step in scores:
                window = [scores[window_step] for window_step in sorted(scores) if 0 < window_step <= step][-3:]
                print(f"  step {step}: predicted {float(predict(step)):.2f}, snapshot {scores[step]:.2f}, mean of last three snapshots {np.mean(window):.2f}")
        print(f"  predicted at {args.extrapolate_to_step}: {float(predict(args.extrapolate_to_step)):.2f}")
    axes.axvline(args.fit_max_step, color=AXIS, linewidth=1.2)
    axes.annotate("fit ends here", (args.fit_max_step, 1.0), xycoords=("data", "axes fraction"), xytext=(-5, -4), textcoords="offset points",
                  ha="right", va="top", fontsize=9.5, color=SECONDARY_INK)
    axes.set_xscale("log", base=2)
    ticks = [tick for tick in (75, 150, 300, 600, 1200, 2400, 4800, 9600, 19200) if first_step / 1.5 <= tick <= args.extrapolate_to_step]
    axes.set_xticks(ticks)
    axes.set_xticklabels([f"{tick:,}" for tick in ticks])
    axes.set_xlabel("Training step (log scale); dotted line: the zero-shot model", color=SECONDARY_INK, fontsize=11)
    axes.set_ylabel(args.metric_label, color=SECONDARY_INK, fontsize=11)
    axes.set_title(args.title, color=INK, fontsize=13, loc="left")
    axes.legend(frameon=False, fontsize=9, labelcolor=SECONDARY_INK, loc="lower right", bbox_to_anchor=(1, 0.05), ncol=2)
    figure.tight_layout()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=160, facecolor=SURFACE)
    print("wrote", args.output)


if __name__ == "__main__":
    main()
