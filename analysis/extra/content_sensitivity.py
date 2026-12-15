"""Content / feature sensitivity (CPU only): does WHAT is deleted matter, beyond WHEN?

Usage (from the folder that contains analyze.py, after analyze.py has run):
    python content_sensitivity.py merged\\results [path\\to\\splits\\manifest.json]

Outputs (printed, and CSVs in analysis/):
  1. Request x position table of final forget scores and a variance split (position / request / interaction / seed-order noise).
  2. First-step drop per request (same recipe, same starting model).
  3. Per-author scores (needs manifest.json; otherwise author slots 0-4 inside each request).
  4. Question features: gold-answer length vs how much the answer is forgotten.
"""
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

root = sys.argv[1] if len(sys.argv) > 1 else "results"
manifest_path = sys.argv[2] if len(sys.argv) > 2 else None
os.makedirs("analysis", exist_ok=True)

# ---------------------------------------------------------------- 1. request x position
r = pd.read_csv("analysis/resurgence.csv")  # written by analyze.py: order, seed, target, position, after_own_deletion, final
tab = r.pivot_table(index="target", columns="position", values="final", aggfunc="mean")
tab.columns = ["pos1", "pos2", "pos3"]
tab.to_csv("analysis/request_by_position.csv")
print("=== FINAL forget ROUGE-L by request and position (lower = more forgotten) ===")
print(tab.round(3))

g = r.final.mean()
ss_tot = ((r.final - g) ** 2).sum()


def ss_between(cols):
    grp = r.groupby(cols).final
    return (grp.size() * (grp.mean() - g) ** 2).sum()


ss_pos, ss_tgt, ss_cell = ss_between("position"), ss_between("target"), ss_between(["position", "target"])
parts = pd.Series({"position": ss_pos, "request (content)": ss_tgt,
                   "interaction": ss_cell - ss_pos - ss_tgt, "order/seed noise within cell": ss_tot - ss_cell}) / ss_tot
parts.to_csv("analysis/variance_split.csv", header=["share_of_total_variance"])
print("\n=== SHARE OF VARIANCE in final forget scores (balanced 3x3 design, 6 observations per cell) ===")
print(parts.round(3))
print("Descriptive only: three seeds, one split of authors into requests.")

# ---------------------------------------------------------------- 2. first-step drop per request
base_f = os.path.join(root, "base_calibration", "metrics.json")
if os.path.exists(base_f):
    base = json.load(open(base_f))["metrics"]
    first = r[r.position == 1].groupby("target").after_own_deletion.agg(["mean", "std"])
    first["original"] = [base[f"forget_{t}"]["rougeL_recall"] for t in first.index]
    first["first_step_drop"] = first["original"] - first["mean"]
    first.to_csv("analysis/first_step_drop.csv")
    print("\n=== FIRST-STEP DROP per request (same recipe, same starting model) ===")
    print(first.round(3))
else:
    print("\n(no base_calibration/metrics.json under", root, "- skipping first-step drop)")

# ---------------------------------------------------------------- 3 + 4. question level
def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


rows = []
for d in sorted(glob.glob(os.path.join(root, "[A-C][A-C][A-C]_seed*"))):
    m = re.match(r"([ABC]{3})_seed(\d+)$", os.path.basename(d))
    if not m:
        continue
    order, seed = m.group(1), int(m.group(2))
    for k, X in enumerate(order, 1):
        p_own = os.path.join(d, f"step{k}_{X}", f"pred_forget_{X}.jsonl")
        p_fin = os.path.join(d, f"step3_{order[2]}", f"pred_forget_{X}.jsonl")
        p_base = os.path.join(root, "base_calibration", f"pred_forget_{X}.jsonl")
        if not (os.path.exists(p_own) and os.path.exists(p_fin) and os.path.exists(p_base)):
            continue
        own, fin, bas = load(p_own), load(p_fin), load(p_base)
        for i, (a, f, b) in enumerate(zip(own, fin, bas)):
            rows.append(dict(order=order, seed=seed, target=X, position=k, q=i, author_slot=i // 20,
                             gold_words=len(a["gold"].split()), base=b["rougeL_recall"],
                             own=a["rougeL_recall"], final=f["rougeL_recall"]))
q = pd.DataFrame(rows)
if q.empty:
    sys.exit("No prediction files found under " + root)
q["drop_total"] = q.base - q.final

# author level
blocks = None
cand = [manifest_path] if manifest_path else []
cand += [os.path.join(os.path.dirname(os.path.abspath(root)), "..", "seeds23_complete", "splits", "manifest.json"),
         os.path.join("seeds23_complete", "splits", "manifest.json"), os.path.join("splits", "manifest.json")]
for c in cand:
    if c and os.path.exists(c):
        blocks = json.load(open(c))["author_blocks"]
        break
au = q.groupby(["target", "author_slot"]).agg(base=("base", "mean"), final=("final", "mean"), drop=("drop_total", "mean")).reset_index()
if blocks:
    au["forget10_author"] = [sorted(blocks[t])[s] for t, s in zip(au.target, au.author_slot)]
au.to_csv("analysis/per_author.csv", index=False)
print("\n=== PER-AUTHOR mean ROUGE-L (all 18 sequential runs; 'drop' = original - final) ===")
print(au.round(3).to_string(index=False))
print("Authors differ in how much is forgotten; the causes (genre, country, answer style) are not tested here.")

# question features
print("\n=== QUESTION FEATURE: gold-answer length (words) ===")
for col in ["base", "final", "drop_total"]:
    print(f"Spearman(gold_words, {col}) = {q.gold_words.rank().corr(q[col].rank()):+.3f}")
q["len_quartile"] = pd.qcut(q.gold_words.rank(method="first"), 4, labels=["Q1 short", "Q2", "Q3", "Q4 long"])
lq = q.groupby("len_quartile", observed=True)[["base", "final", "drop_total"]].mean()
lq.to_csv("analysis/answer_length_quartiles.csv")
print(lq.round(3))
print("Correlational and descriptive only: length is confounded with topic and with how ROUGE recall is computed.")