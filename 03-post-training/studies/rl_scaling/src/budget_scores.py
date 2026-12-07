"""The score tables of the RL scaling README, from trunk snapshots only.

Windowed score of a budget: the mean of the last three trunk snapshots up to that step (greedy Acc@0.5 and Acc@0.9).
T=1 and Pass@4 need 4 samples per expression. They are scored 60 steps past each budget, at the end of the constant-rate
control run (run_decay_controls.sh), so they are also from the constant-rate trunk.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BUDGETS = (150, 300, 600, 1200, 2400, 4800)


def snapshots(run):
    path = ROOT / "ckpts" / run / "dev_subset4500_curve.jsonl"
    return {record["step"]: record for record in map(json.loads, open(path))} if path.exists() else {}


def windowed(trunk_snapshots, budget, metric, window=3):
    steps = [step for step in sorted(trunk_snapshots) if 0 < step <= budget][-window:]
    return 100 * sum(trunk_snapshots[step][metric] for step in steps) / len(steps)


def control_end(trunk, budget):
    path = ROOT / "ckpts" / f"{trunk}_control_step{budget}" / "dev_subset4500_best.json"
    return json.load(open(path)) if path.exists() else {}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trunks", nargs="+", help="trunk run names under ckpts/ (default: every scaling trunk)")
    args = parser.parse_args()
    trunks = args.trunks or sorted(path.name for path in (ROOT / "ckpts").glob("scaling_*")
                                   if "_branch_step" not in path.name and "_control_step" not in path.name)
    for trunk in trunks:
        trunk_snapshots = snapshots(trunk)
        if not trunk_snapshots:
            continue
        print(trunk)
        if 0 in trunk_snapshots:
            print(f"  zero-shot       acc@0.5 {100 * trunk_snapshots[0]['dev_acc@0.5']:.2f}  acc@0.9 {100 * trunk_snapshots[0]['dev_acc@0.9']:.2f}"
                  f"  wrong_object {100 * trunk_snapshots[0]['wrong_object_rate']:.2f}")
        for budget in BUDGETS:
            if budget not in trunk_snapshots:
                continue
            line = (f"  budget {budget:>5}: windowed acc@0.5 {windowed(trunk_snapshots, budget, 'dev_acc@0.5'):.2f}  acc@0.9 {windowed(trunk_snapshots, budget, 'dev_acc@0.9'):.2f}"
                    f" | snapshot acc@0.5 {100 * trunk_snapshots[budget]['dev_acc@0.5']:.2f}  acc@0.9 {100 * trunk_snapshots[budget]['dev_acc@0.9']:.2f}"
                    f"  wrong_object {100 * trunk_snapshots[budget]['wrong_object_rate']:.2f}")
            sampled = control_end(trunk, budget)
            if "pass@4" in sampled:
                line += (f" | step {sampled['step']}: acc@0.5 {100 * sampled['dev_acc@0.5']:.2f}  acc@0.9 {100 * sampled['dev_acc@0.9']:.2f}"
                         f"  wrong_object {100 * sampled['wrong_object_rate']:.2f}  T=1 {100 * sampled['sampled_acc@0.5']:.2f}  pass@4 {100 * sampled['pass@4']:.2f}")
            print(line)


if __name__ == "__main__":
    main()
