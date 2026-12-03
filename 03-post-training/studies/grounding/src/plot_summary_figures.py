"""Summary figures from the saved scores (no model is run).

figures/summary_<section>.png: greedy Acc@0.5 on the dev subset of the zero-shot models and the selected models up to that section.
figures/summary_test.png: the same for the models that went to the full test set.

figures/sharp_vs_broad.png: T=1 accuracy against Pass@4 at each run's best checkpoint, one marker per method family.
figures/teacher_vs_student.png: the teacher's dev-subset Acc@0.5 against the distilled student's, for both distillation steps.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
FIGURES = Path(__file__).resolve().parents[1] / "figures"
SURFACE, INK, SECONDARY_INK, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, GREEN, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"  # the categorical slots of plot_dev_curves.py

BASE_MODEL = {"sampled_acc@0.5": 0.6980, "pass@4": 0.8727}  # Qwen3.5-0.8B zero-shot, from the README
TEACHERS = {"teacher2b": ("2B", "qwen3.5_2b"), "teacher2b_grpo": ("2B + GRPO", "qwen3.5_2b_grpo"), "teacher4b": ("4B", "qwen3.5_4b"),
            "teacher9b": ("9B", "qwen3.5_9b"), "teacher35b": ("35B", "qwen3.5_35b_a3b_gptq_int4")}
WITHOUT_LARGE_TEACHERS = "--without_large_teachers" in sys.argv  # draw every figure as if the 9B and 35B teachers were never used
if WITHOUT_LARGE_TEACHERS:
    TEACHERS = {teacher: value for teacher, value in TEACHERS.items() if teacher not in ("teacher9b", "teacher35b")}


def drop_large_teachers(rows):
    """Remove rows that name the 9B or 35B model, when the figures are drawn without them."""
    if not WITHOUT_LARGE_TEACHERS:
        return rows
    return [row for row in rows if not any(marker in " ".join(str(cell) for cell in row).lower() for marker in ("9b", "35b"))]
GRPO_RUNS = ["grounding_lr5e-6_cosine", "grounding_lr5e-6_wsd", "grounding_lr1e-5_cosine", "grounding_lr1e-5_wsd", "grounding_lr2e-5_cosine",
             "grounding_lr2e-5_wsd", "grounding_reward_iou_hit", "grounding_reward_giou", "grounding_variant_no_std_scaling",
             "grounding_variant_hard_prompts", "grounding_variant_reuse_rollouts", "grounding_variant_reuse_clip_higher",
             "grounding_variant_token_loss", "grounding_combo_hard_token", "grounding_combo_token_reuse", "grounding_combo_mixed_token",
             "grounding_sft_then_grpo", "grounding_group_revision", "grounding_reward_quantile"]


def best_checkpoint(run):
    path = ROOT / "ckpts" / run / "dev_subset4500_best.json"
    return json.loads(path.read_text()) if path.exists() else None


def style_axes(axes):
    axes.set_facecolor(SURFACE)
    axes.grid(color=GRID, linewidth=0.8)
    axes.set_axisbelow(True)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color(AXIS)
    axes.tick_params(colors=SECONDARY_INK, labelsize=10)


def sharp_vs_broad():
    families = [  # label, color, marker, list of (run, direct label or None)
        ("GRPO runs (19, every variant and stack)", BLUE, "o", [(run, None) for run in GRPO_RUNS]),
        ("SFT on gold boxes", YELLOW, "D", [("grounding_sft_prompts18000", "SFT on gold boxes")]),
        ("Off-policy distillation (label: teacher)", GREEN, "s", [(f"grounding_distill_offpolicy_{teacher}", name) for teacher, (name, _) in TEACHERS.items()]),
        ("+ on-policy distillation (label: teacher)", ORANGE, "^",
         [(f"grounding_distill_offpolicy_then_onpolicy_{teacher}", name) for teacher, (name, _) in TEACHERS.items()]),
    ]
    figure, axes = plt.subplots(figsize=(9, 6), facecolor=SURFACE)
    style_axes(axes)
    axes.scatter([100 * BASE_MODEL["sampled_acc@0.5"]], [100 * BASE_MODEL["pass@4"]], s=90, color=INK, marker="X", label="Qwen3.5-0.8B, zero-shot",
                 edgecolors=SURFACE, linewidths=1.2, zorder=3)
    for label, color, marker, members in families:
        points = [(best_checkpoint(run), direct_label) for run, direct_label in members]
        points = [(best, direct_label) for best, direct_label in points if best and "pass@4" in best]
        axes.scatter([100 * best["sampled_acc@0.5"] for best, _ in points], [100 * best["pass@4"] for best, _ in points], s=80, color=color,
                     marker=marker, label=label, edgecolors=SURFACE, linewidths=1.2, zorder=3)
        for best, direct_label in points:
            if direct_label:
                below = direct_label == "2B + GRPO"  # these two labels would run into a neighbor above them
                axes.annotate(direct_label, (100 * best["sampled_acc@0.5"], 100 * best["pass@4"]), xytext=(0, -16) if below else (7, 5),
                              textcoords="offset points", fontsize=9, color=SECONDARY_INK, ha="center" if below else "left")
    axes.set_xlabel("T=1 accuracy: mean Acc@0.5 of 4 samples (sharper →)", color=SECONDARY_INK, fontsize=11)
    axes.set_ylabel("Pass@4: at least 1 of 4 samples hits (broader ↑)", color=SECONDARY_INK, fontsize=11)
    axes.set_title("Sharp against broad, dev subset, each run's best checkpoint", color=INK, fontsize=13, loc="left")
    axes.legend(frameon=False, fontsize=10, labelcolor=SECONDARY_INK, loc="lower left")
    figure.tight_layout()
    figure.savefig(FIGURES / "sharp_vs_broad.png", dpi=160, facecolor=SURFACE)


def teacher_accuracy(file_stem):
    rows = [json.loads(line) for line in open(ROOT / "results/grounding_teachers" / f"{file_stem}.jsonl")]
    return 100 * sum(row["iou"] >= 0.5 for row in rows) / len(rows)


def teacher_vs_student():
    figure, axes = plt.subplots(figsize=(9, 6), facecolor=SURFACE)
    style_axes(axes)
    for reference_score, reference_label in [(83.76, "SFT on gold boxes, 83.76"), (85.02, "SFT, then GRPO, 85.02")]:
        axes.axhline(reference_score, color=MUTED, linewidth=1.2, linestyle=":")
        axes.annotate(reference_label, (88.0, reference_score), xytext=(0, 4), textcoords="offset points", fontsize=9, color=MUTED)
    for prefix, label, color, marker, line_style in [("grounding_distill_offpolicy_", "Off-policy distillation", GREEN, "s", "--"),
                                                     ("grounding_distill_offpolicy_then_onpolicy_", "+ on-policy distillation", ORANGE, "^", "-")]:
        points = sorted((teacher_accuracy(file_stem), 100 * best_checkpoint(prefix + teacher)["dev_acc@0.5"], name)
                        for teacher, (name, file_stem) in TEACHERS.items() if not teacher.startswith("teacher2b"))  # the zero-shot teachers of part 2
        axes.plot([point[0] for point in points], [point[1] for point in points], color=color, marker=marker, markersize=9, linewidth=2,
                  linestyle=line_style, label=label, markeredgecolor=SURFACE, markeredgewidth=1.2)
        if prefix.endswith("onpolicy_"):
            for teacher_score, student_score, name in points:
                axes.annotate(name, (teacher_score, student_score), xytext=(-4, 9), textcoords="offset points", fontsize=9.5, color=SECONDARY_INK,
                              ha="right")
    axes.set_xlabel("Teacher, greedy Acc@0.5 on the dev subset", color=SECONDARY_INK, fontsize=11)
    axes.set_ylabel("Qwen3.5-0.8B student, greedy Acc@0.5 on the dev subset", color=SECONDARY_INK, fontsize=11)
    axes.set_title("The teacher's score sets the student's", color=INK, fontsize=13, loc="left")
    axes.legend(frameon=False, fontsize=10, labelcolor=SECONDARY_INK, loc="lower right")
    figure.tight_layout()
    figure.savefig(FIGURES / "teacher_vs_student.png", dpi=160, facecolor=SURFACE)


def dev_score(run):
    return 100 * best_checkpoint(run)["dev_acc@0.5"]


def zero_shot_score(run):
    """Step 0 of a run's dev curve: the start model, scored by the same script as the checkpoints."""
    first_record = json.loads(open(ROOT / "ckpts" / run / "dev_subset4500_curve.jsonl").readline())
    assert first_record["step"] == 0
    return 100 * first_record["dev_acc@0.5"]


def dot_chart(rows, title, axis_label, output_name, new_label="", kinds=None):
    """rows: (name, score, kind) from top to bottom; kind is a key of kinds (default: "zero_shot", "earlier" or "new")."""
    kinds = kinds or {"zero_shot": ("Zero-shot", MUTED, "D"), "earlier": ("Selected in earlier sections", BLUE, "o"),
                      "new": (new_label, ORANGE, "s")}
    figure, axes = plt.subplots(figsize=(9, 0.42 * len(rows) + 1.6), facecolor=SURFACE)
    style_axes(axes)
    axes.grid(axis="y", visible=False)
    positions = list(range(len(rows) - 1, -1, -1))
    for kind, (label, color, marker) in kinds.items():
        members = [(position, score) for position, (_, score, row_kind) in zip(positions, rows) if row_kind == kind]
        if members:
            axes.scatter([score for _, score in members], [position for position, _ in members], s=95, color=color, marker=marker, label=label,
                         edgecolors=SURFACE, linewidths=1.2, zorder=3)
    best_trained = max(score for name, score, kind in rows if kind != "zero_shot" and "teacher" not in name)  # the best 0.8B model
    for position, (name, score, kind) in zip(positions, rows):
        axes.annotate(f"{score:.2f}", (score, position), xytext=(9, 0), textcoords="offset points", va="center", fontsize=10, color=INK,
                      fontweight="bold" if kind != "zero_shot" and score == best_trained else "normal")
    axes.set_yticks(positions)
    axes.set_yticklabels([name for name, _, _ in rows], fontsize=10, color=INK)
    scores = [score for _, score, _ in rows]
    axes.set_xlim(min(scores) - 0.8, max(scores) + 1.4)
    axes.set_ylim(-0.7, len(rows) - 0.3)
    axes.set_xlabel(axis_label, color=SECONDARY_INK, fontsize=11)
    axes.set_title(title, color=INK, fontsize=13, loc="left")
    axes.legend(frameon=False, fontsize=9.5, labelcolor=SECONDARY_INK, loc="upper center", bbox_to_anchor=(0.5, -0.9 / (0.42 * len(rows) + 1.6)),
                ncol=min(len(kinds), 5))
    figure.tight_layout()
    figure.savefig(FIGURES / output_name, dpi=160, facecolor=SURFACE, bbox_inches="tight")
    plt.close(figure)


KINDS = {"zero_shot": ("Zero-shot", MUTED, "D"), "grpo": ("GRPO", BLUE, "o"), "variants": ("GRPO variants", GREEN, "^"),
         "other_rl": ("Other RL techniques", YELLOW, "v"), "beyond_rl": ("Beyond RL", ORANGE, "s")}  # one color per part of the study


def section_summaries():
    zero_shot = [("Qwen3.5-0.8B", zero_shot_score("grounding_lr1e-5_wsd"), "zero_shot"),
                 ("Qwen3.5-2B", zero_shot_score("grounding_teacher2b_grpo"), "zero_shot")]
    grpo = ("GRPO (lr 1e-5, WSD, IoU reward)", dev_score("grounding_lr1e-5_wsd"), "grpo")
    token_loss = ("GRPO + token loss", dev_score("grounding_variant_token_loss"), "variants")
    sft_then_grpo = ("SFT → GRPO", dev_score("grounding_sft_then_grpo"), "other_rl")
    axis_label = "Greedy Acc@0.5 on the dev subset, best checkpoint"

    tuning = [(f"GRPO, lr {rate}, {schedule_name}", dev_score(f"grounding_lr{rate}_{schedule}"), "grpo")
              for rate in ["5e-6", "1e-5", "2e-5"] for schedule, schedule_name in [("cosine", "cosine"), ("wsd", "WSD")]
              if (rate, schedule) != ("1e-5", "wsd")]
    dot_chart(zero_shot + tuning + [grpo, ("GRPO, IoU + hit reward", dev_score("grounding_reward_iou_hit"), "grpo"),
                                    ("GRPO, GIoU reward", dev_score("grounding_reward_giou"), "grpo")],
              "Dev subset Acc@0.5 up to GRPO", axis_label, "summary_grpo.png", kinds=KINDS)
    dot_chart(zero_shot + [grpo, ("GRPO, no std scaling", dev_score("grounding_variant_no_std_scaling"), "variants"),
                           ("GRPO + hard prompts", dev_score("grounding_variant_hard_prompts"), "variants"),
                           ("GRPO + rollout reuse", dev_score("grounding_variant_reuse_rollouts"), "variants"),
                           ("GRPO + rollout reuse + clip-higher", dev_score("grounding_variant_reuse_clip_higher"), "variants"), token_loss,
                           ("GRPO + hard prompts + token loss", dev_score("grounding_combo_hard_token"), "variants"),
                           ("GRPO + token loss + rollout reuse", dev_score("grounding_combo_token_reuse"), "variants"),
                           ("GRPO + token loss + mixed sampling", dev_score("grounding_combo_mixed_token"), "variants")],
              "Dev subset Acc@0.5 up to the GRPO variants", axis_label, "summary_grpo_variants.png", kinds=KINDS)
    dot_chart(zero_shot + [grpo, token_loss, ("SFT only", dev_score("grounding_sft_prompts18000"), "other_rl"), sft_then_grpo,
                           ("GRPO + token loss + group revision", dev_score("grounding_group_revision"), "other_rl"),
                           ("GRPO + token loss + quantile reward", dev_score("grounding_reward_quantile"), "other_rl")],
              "Dev subset Acc@0.5 up to the other RL techniques", axis_label, "summary_other_rl.png", kinds=KINDS)
    teachers = [(f"Qwen3.5-{name}", teacher_accuracy(file_stem), "zero_shot") for name, file_stem in
                drop_large_teachers([("4B", "qwen3.5_4b"), ("9B", "qwen3.5_9b"), ("35B-A3B", "qwen3.5_35b_a3b_gptq_int4")])]
    distilled = []
    for teacher, name in drop_large_teachers([("teacher2b", "2B"), ("teacher2b_grpo", "2B + GRPO"), ("teacher4b", "4B"), ("teacher9b", "9B"),
                                              ("teacher35b", "35B")]):
        distilled.append((f"Distilled from {name}, off-policy", dev_score(f"grounding_distill_offpolicy_{teacher}"), "beyond_rl"))
        distilled.append((f"Distilled from {name}, + on-policy", dev_score(f"grounding_distill_offpolicy_then_onpolicy_{teacher}"), "beyond_rl"))
    dot_chart(zero_shot + teachers + [grpo, token_loss, sft_then_grpo,
                                      ("Qwen3.5-2B + GRPO (a teacher)", dev_score("grounding_teacher2b_grpo"), "beyond_rl")] + distilled,
              "Dev subset Acc@0.5 up to distillation (students are Qwen3.5-0.8B)", axis_label, "summary_beyond_rl.png", kinds=KINDS)
    test_summary()


def test_score(result_dir):
    """Dataset-averaged Acc@0.5 on the full test splits; RefCOCO and RefCOCO+ average testA and testB."""
    results = json.loads((ROOT / "results" / result_dir / "results_grounding.json").read_text())["results"]
    accuracy = {name: round(100 * results[f"grounding_{name}"]["acc@0.5"], 2) for name in  # rounded per split, as in the README tables
                ["refcoco_testA", "refcoco_testB", "refcoco_plus_testA", "refcoco_plus_testB", "refcocog_test"]}
    return ((accuracy["refcoco_testA"] + accuracy["refcoco_testB"]) / 2 + (accuracy["refcoco_plus_testA"] + accuracy["refcoco_plus_testB"]) / 2
            + accuracy["refcocog_test"]) / 3


def test_summary():
    rows = [("Qwen3.5-0.8B", "instruct/grounding", "zero_shot"), ("Qwen3.5-2B", "instruct_2b/grounding", "zero_shot"),
            ("Qwen3.5-35B-A3B (the teacher)", "instruct_35b_a3b/grounding", "zero_shot"),
            ("GRPO (lr 1e-5, WSD, IoU reward)", "grounding_lr1e-5_wsd/grounding_step200", "grpo"),
            ("GRPO + hard prompts", "grounding_variant_hard_prompts/grounding_step250", "variants"),
            ("GRPO + rollout reuse", "grounding_variant_reuse_rollouts/grounding", "variants"),
            ("GRPO + token loss", "grounding_variant_token_loss/grounding", "variants"),
            ("GRPO + hard prompts + token loss", "grounding_combo_hard_token/grounding", "variants"),
            ("SFT → GRPO", "grounding_sft_then_grpo/grounding_step200", "other_rl"),
            ("GRPO + token loss + group revision", "grounding_group_revision/grounding_step200", "other_rl"),
            ("GRPO + token loss + quantile reward", "grounding_reward_quantile/grounding_step200", "other_rl"),
            ("Qwen3.5-2B + GRPO (a teacher)", "grounding_teacher2b_grpo/grounding", "beyond_rl"),
            ("Distilled from 2B + GRPO, + on-policy", "grounding_distill_offpolicy_then_onpolicy_teacher2b_grpo/grounding_step250", "beyond_rl"),
            ("Distilled from 4B, + on-policy", "grounding_distill_offpolicy_then_onpolicy_teacher4b/grounding", "beyond_rl"),
            ("Distilled from 35B, off-policy", "grounding_distill_offpolicy_teacher35b/grounding", "beyond_rl"),
            ("Distilled from 35B, + on-policy", "grounding_distill_offpolicy_then_onpolicy_teacher35b/grounding", "beyond_rl")]
    rows = [row for row in drop_large_teachers(rows) if (ROOT / "results" / row[1] / "results_grounding.json").exists()]
    dot_chart([(name, test_score(result_dir), kind) for name, result_dir, kind in rows],
              "Test Acc@0.5 on RefCOCO, RefCOCO+ and RefCOCOg",
              "Greedy Acc@0.5 on the full test set", "summary_test.png", kinds=KINDS)


def distillation_steps():
    """Base model, step 1 and step 2: distillation from each zero-shot teacher against the same two steps with gold boxes (SFT, then GRPO)."""
    base = {"dev_acc@0.5": 0.7884, **BASE_MODEL}
    paths = [("Gold boxes: SFT, then GRPO", MUTED, "D", "--",
              [base, best_checkpoint("grounding_sft_prompts18000"), best_checkpoint("grounding_sft_then_grpo")])]
    for (teacher, (name, _)), color, marker in zip([item for item in TEACHERS.items() if not item[0].startswith("teacher2b")],
                                                   [BLUE, GREEN, ORANGE], ["o", "^", "s"]):
        paths.append((f"No gold box: distillation from {name}", color, marker, "-",
                      [base, best_checkpoint(f"grounding_distill_offpolicy_{teacher}"),
                       best_checkpoint(f"grounding_distill_offpolicy_then_onpolicy_{teacher}")]))
    panels = [("dev_acc@0.5", "Greedy Acc@0.5"), ("sampled_acc@0.5", "T=1 accuracy (sharp)"), ("pass@4", "Pass@4 (broad)")]
    figure, all_axes = plt.subplots(1, 3, figsize=(12, 4.2), facecolor=SURFACE)
    for axes, (metric, panel_title) in zip(all_axes, panels):
        style_axes(axes)
        for label, color, marker, line_style, stages in paths:
            values = [100 * stage[metric] for stage in stages]
            axes.plot(range(3), values, color=color, marker=marker, markersize=8, linewidth=2, linestyle=line_style, label=label,
                      markeredgecolor=SURFACE, markeredgewidth=1.2)
            if len(paths) == 2:  # room for value labels only with one teacher
                for position, value in enumerate(values[1:], start=1):
                    below = value < 100 * paths[1 if label.startswith("Gold") else 0][4][position][metric]  # the lower line gets its label below
                    axes.annotate(f"{value:.1f}", (position, value), xytext=(0, -15 if below else 8), textcoords="offset points", ha="center",
                                  fontsize=9, color=SECONDARY_INK)
        axes.annotate(f"{100 * base[metric]:.1f}", (0, 100 * base[metric]), xytext=(8, -4), textcoords="offset points", fontsize=9,
                      color=SECONDARY_INK)
        axes.set_xticks(range(3))
        axes.set_xticklabels(["Base model", "Step 1:\nSFT / off-policy", "Step 2:\nGRPO / on-policy"], fontsize=9.5, color=INK)
        axes.set_xlim(-0.3, 2.3)
        axes.set_title(panel_title, color=INK, fontsize=12, loc="left")
    handles, labels = all_axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, frameon=False, fontsize=10, labelcolor=SECONDARY_INK, loc="lower center", ncol=len(paths),
                  bbox_to_anchor=(0.5, -0.06))
    figure.suptitle("Two distillation steps without gold boxes, against the same two steps with gold boxes (dev subset)", color=INK, fontsize=13,
                    x=0.01, ha="left")
    figure.tight_layout()
    figure.savefig(FIGURES / "distillation_steps.png", dpi=160, facecolor=SURFACE, bbox_inches="tight")
    plt.close(figure)


def distillation_gain():
    """Base model, off-policy and on-policy distillation from the 4B teacher on three metrics, with the teacher's own greedy score."""
    stages = [("Qwen3.5-0.8B, base model", MUTED, "D", {"dev_acc@0.5": 0.7884, **BASE_MODEL}),
              ("+ off-policy distillation", GREEN, "s", best_checkpoint("grounding_distill_offpolicy_teacher4b")),
              ("+ on-policy distillation", ORANGE, "^", best_checkpoint("grounding_distill_offpolicy_then_onpolicy_teacher4b"))]
    metrics = [("dev_acc@0.5", "Greedy Acc@0.5"), ("sampled_acc@0.5", "T=1 accuracy (sharp)"), ("pass@4", "Pass@4 (broad)")]
    teacher_score = teacher_accuracy("qwen3.5_4b")
    figure, axes = plt.subplots(figsize=(9.5, 3.8), facecolor=SURFACE)
    style_axes(axes)
    axes.grid(axis="y", visible=False)
    positions = [2, 1, 0]
    for position, (metric, _) in zip(positions, metrics):
        values = [100 * stage[3][metric] for stage in stages]
        axes.plot([min(values), max(values)], [position, position], color=AXIS, linewidth=2.5, zorder=2)
        for index, value in enumerate(values):
            previous = values[index - 1] if index else None
            text = f"{value:.1f}" if previous is None else f"{value:.1f} ({value - previous:+.1f})"
            lower_row = index == 1  # the middle stage is labeled below the line, so labels of close points do not collide
            axes.annotate(text, (value, position), xytext=(0, -17 if lower_row else 10), textcoords="offset points", ha="center", fontsize=9.5,
                          color=INK)
    for label, color, marker, stage in stages:
        axes.scatter([100 * stage[metric] for metric, _ in metrics], positions, s=100, color=color, marker=marker, label=label, edgecolors=SURFACE,
                     linewidths=1.2, zorder=3)
    axes.scatter([teacher_score], [2], s=100, color=INK, marker="X", label="Qwen3.5-4B, the teacher", edgecolors=SURFACE, linewidths=1.2, zorder=3)
    axes.plot([100 * stages[2][3]["dev_acc@0.5"], teacher_score], [2, 2], color=AXIS, linewidth=1.5, linestyle=":", zorder=1)
    axes.annotate(f"{teacher_score:.1f}", (teacher_score, 2), xytext=(0, 10), textcoords="offset points", ha="center", fontsize=9.5, color=INK)
    axes.set_yticks(positions)
    axes.set_yticklabels([name for _, name in metrics], fontsize=10.5, color=INK)
    axes.set_ylim(-0.7, 2.7)
    axes.set_xlim(67.5, 92.5)
    axes.set_xlabel("Dev subset, best checkpoint (%)", color=SECONDARY_INK, fontsize=11)
    axes.set_title("What each distillation step adds to Qwen3.5-0.8B (teacher: Qwen3.5-4B, no gold box)", color=INK, fontsize=13, loc="left")
    axes.legend(frameon=False, fontsize=9.5, labelcolor=SECONDARY_INK, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4)
    figure.savefig(FIGURES / "distillation_gain.png", dpi=160, facecolor=SURFACE, bbox_inches="tight")
    plt.close(figure)


def rl_teacher_gain():
    """Qwen3.5-2B as a teacher, zero-shot against trained with GRPO: the teacher's own score and its student's after each distillation step."""
    rows = [("Teacher itself (Qwen3.5-2B)", zero_shot_score("grounding_teacher2b_grpo"), dev_score("grounding_teacher2b_grpo")),
            ("0.8B student, off-policy distillation", dev_score("grounding_distill_offpolicy_teacher2b"),
             dev_score("grounding_distill_offpolicy_teacher2b_grpo")),
            ("0.8B student, + on-policy distillation", dev_score("grounding_distill_offpolicy_then_onpolicy_teacher2b"),
             dev_score("grounding_distill_offpolicy_then_onpolicy_teacher2b_grpo"))]
    figure, axes = plt.subplots(figsize=(9, 3.6), facecolor=SURFACE)
    style_axes(axes)
    axes.grid(axis="y", visible=False)
    positions = [2, 1, 0]
    for position, (_, zero_shot_teacher, rl_teacher) in zip(positions, rows):
        axes.plot([zero_shot_teacher, rl_teacher], [position, position], color=AXIS, linewidth=2.5, zorder=2)
        axes.annotate(f"+{rl_teacher - zero_shot_teacher:.1f}", ((zero_shot_teacher + rl_teacher) / 2, position), xytext=(0, 7),
                      textcoords="offset points", ha="center", fontsize=10, color=INK, fontweight="bold")
        axes.annotate(f"{zero_shot_teacher:.2f}", (zero_shot_teacher, position), xytext=(-9, 0), textcoords="offset points", ha="right", va="center",
                      fontsize=10, color=INK)
        axes.annotate(f"{rl_teacher:.2f}", (rl_teacher, position), xytext=(9, 0), textcoords="offset points", ha="left", va="center", fontsize=10,
                      color=INK)
    axes.scatter([row[1] for row in rows], positions, s=95, color=MUTED, marker="D", label="Teacher: Qwen3.5-2B, zero-shot", edgecolors=SURFACE,
                 linewidths=1.2, zorder=3)
    axes.scatter([row[2] for row in rows], positions, s=95, color=ORANGE, marker="s", label="Teacher: Qwen3.5-2B + GRPO", edgecolors=SURFACE,
                 linewidths=1.2, zorder=3)
    axes.set_yticks(positions)
    axes.set_yticklabels([row[0] for row in rows], fontsize=10, color=INK)
    axes.set_ylim(-0.6, 2.6)
    axes.set_xlim(80.2, 89.6)
    axes.set_xlabel("Greedy Acc@0.5 on the dev subset, best checkpoint", color=SECONDARY_INK, fontsize=11)
    axes.set_title("GRPO on the teacher first, then distillation", color=INK, fontsize=13, loc="left")
    axes.legend(frameon=False, fontsize=9.5, labelcolor=SECONDARY_INK, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    figure.savefig(FIGURES / "rl_teacher_gain.png", dpi=160, facecolor=SURFACE, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    sharp_vs_broad()
    if not WITHOUT_LARGE_TEACHERS:  # with one zero-shot teacher left there is no curve to draw
        teacher_vs_student()
    if WITHOUT_LARGE_TEACHERS:
        distillation_gain()  # one teacher: what each step adds
    else:
        distillation_steps()  # several teachers: one line per teacher
    rl_teacher_gain()
    section_summaries()
