"""Robustness checks without pseudo-replication (CPU only).

Usage (from the folder with analyze.py, after analyze.py has run):
    python robustness.py merged\\results

1. Is the position ranking (1st deleted > 2nd > 3rd in final forget ROUGE) consistent across seeds and requests?
   The unit is a (seed, request) pair: 9 pairs. We do NOT treat the 3600 question checks as independent runs.
2. How many question-level 'comebacks' are there at different ROUGE-rise thresholds, and do the same questions
   come back in several runs (systematic) or only once (noise-like)?
"""
import glob
import json
import os
import re
import sys
from collections import Counter

import pandas as pd

root = sys.argv[1] if len(sys.argv) > 1 else "results"

# ---------------------------------------------------------------- 1. position ranking
r = pd.read_csv("analysis/resurgence.csv")
cell = r.groupby(["seed", "target", "position"]).final.mean().unstack("position")
cell.columns = ["pos1", "pos2", "pos3"]
cell["monotone(pos1>pos2>pos3)"] = (cell.pos1 > cell.pos2) & (cell.pos2 > cell.pos3)
print("=== Final forget ROUGE-L by position for each (seed, request); each cell averages 2 orders ===")
print(cell.round(3))
print(f"\nMonotone ranking in {int(cell['monotone(pos1>pos2>pos3)'].sum())} of {len(cell)} (seed, request) pairs.")

per_seed = r.groupby(["seed", "position"]).final.mean().unstack("position")
per_seed.columns = ["pos1", "pos2", "pos3"]
per_seed["pos1-pos3"] = per_seed.pos1 - per_seed.pos3
print("\n=== Per-seed position means (averaged over requests and orders) ===")
print(per_seed.round(3))
print("pos1-pos3 gap per seed: min %.3f, max %.3f (all positive = same direction in every seed)" %
      (per_seed["pos1-pos3"].min(), per_seed["pos1-pos3"].max()))
cell.to_csv("analysis/position_consistency.csv")

# ---------------------------------------------------------------- 2. threshold sensitivity
def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


deltas, key_runs = [], {}
for d in sorted(glob.glob(os.path.join(root, "[A-C][A-C][A-C]_seed*"))):
    m = re.match(r"([ABC]{3})_seed(\d+)$", os.path.basename(d))
    if not m:
        continue
    order, seed = m.group(1), int(m.group(2))
    for k, X in enumerate(order[:2], 1):  # non-last requests only
        p_own = os.path.join(d, f"step{k}_{X}", f"pred_forget_{X}.jsonl")
        p_fin = os.path.join(d, f"step3_{order[2]}", f"pred_forget_{X}.jsonl")
        if not (os.path.exists(p_own) and os.path.exists(p_fin)):
            continue
        for i, (a, f) in enumerate(zip(load(p_own), load(p_fin))):
            deltas.append((X, i, order, seed, f["rougeL_recall"] - a["rougeL_recall"]))
dd = pd.DataFrame(deltas, columns=["target", "q", "order", "seed", "delta"])
if dd.empty:
    sys.exit("No prediction files found under " + root)
print(f"\n=== QUESTION-LEVEL COMEBACKS by threshold (of {len(dd)} question checks) ===")
for t in (0.1, 0.2, 0.3, 0.5):
    print(f"ROUGE-L rise >= {t}: {(dd.delta >= t).sum():5d}  ({(dd.delta >= t).mean():.1%})")
print("Mean change: %.3f; median: %.3f" % (dd.delta.mean(), dd.delta.median()))
hit = dd[dd.delta >= 0.3]
cnt = Counter(zip(hit.target, hit.q))
dist = Counter(cnt.values())
print("\nQuestions (request, index) with a >=0.3 rise in 1, 2, 3... separate runs:", dict(sorted(dist.items())))
print("A question that comes back in several runs is more likely systematic; one-off rises are noise-like.")
print("These are threshold-based ROUGE increases, not proof that information was restored.")