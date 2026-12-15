"""Print a compact table of every finished step, so you can judge a pilot or a tuning sweep at a glance.

    python summarize.py                 # reads ./results
    python summarize.py results_tune    # searches this folder recursively (e.g. results_tune/lr1e-6/A_seed1)

Columns are ROUGE-L recall (0-1). The ORIGINAL MODEL row comes from results/base_calibration.
"""
import glob
import json
import os
import sys

root = sys.argv[1] if len(sys.argv) > 1 else "results"
COLS = ["forget_A", "forget_B", "forget_C", "retain_sub", "real_authors", "world_facts"]


def fmt(m, name):
    return f"{m[name]['rougeL_recall']:.2f}" if name in m else "  - "


W = 40
print(f"{'run / step':{W}s}" + "".join(f"{c:>13s}" for c in COLS) + f"{'train_min':>11s}")
for cand in [os.path.join(root, "base_calibration"), os.path.join("results", "base_calibration")]:
    base = os.path.join(cand, "metrics.json")
    if os.path.exists(base):
        m = json.load(open(base))["metrics"]
        print(f"{'ORIGINAL MODEL':{W}s}" + "".join(f"{fmt(m, c):>13s}" for c in COLS))
        break
runs = sorted(set(glob.glob(os.path.join(root, "**", "*_seed*"), recursive=True)))
for run in runs:
    if not os.path.isdir(run):
        continue
    for step in sorted(glob.glob(os.path.join(run, "step*"))):
        p = os.path.join(step, "metrics.json")
        if not os.path.exists(p):
            continue
        m = json.load(open(p))["metrics"]
        t = os.path.join(step, "timing.json")
        mins = f"{json.load(open(t))['train_sec'] / 60:.1f}" if os.path.exists(t) else "-"
        name = os.path.relpath(run, root) + "/" + os.path.basename(step)
        print(f"{name:{W}s}" + "".join(f"{fmt(m, c):>13s}" for c in COLS) + f"{mins:>11s}")