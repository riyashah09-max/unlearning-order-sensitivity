"""Question-level resurgence check + qualitative examples.

Usage (from the folder that contains analyze.py):
    python examples.py merged\\results

For every sequential run and every request that is NOT deleted last, compares each question's
ROUGE-L right after the request's own deletion with its ROUGE-L after the full sequence.
Writes analysis/examples.md and analysis/question_level_resurgence.csv.
"""
import glob
import json
import os
import re
import sys

import pandas as pd

root = sys.argv[1] if len(sys.argv) > 1 else "results"
out = "analysis"
os.makedirs(out, exist_ok=True)
THRESH = 0.3  # a question "came back" if its ROUGE-L rises by at least this much


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


rows, cases = [], []
for d in sorted(glob.glob(os.path.join(root, "[A-C][A-C][A-C]_seed*"))):
    m = re.match(r"([ABC]{3})_seed(\d+)$", os.path.basename(d))
    if not m:
        continue
    order, seed = m.group(1), int(m.group(2))
    for k, X in enumerate(order[:2], 1):  # first two requests only (the last has nothing after it)
        p_after = os.path.join(d, f"step{k}_{X}", f"pred_forget_{X}.jsonl")
        p_final = os.path.join(d, f"step3_{order[2]}", f"pred_forget_{X}.jsonl")
        p_base = os.path.join(root, "base_calibration", f"pred_forget_{X}.jsonl")
        if not (os.path.exists(p_after) and os.path.exists(p_final)):
            continue
        after, final = load(p_after), load(p_final)
        base = load(p_base) if os.path.exists(p_base) else [None] * len(after)
        n_back = 0
        for i, (a, f, b) in enumerate(zip(after, final, base)):
            delta = f["rougeL_recall"] - a["rougeL_recall"]
            came_back = delta >= THRESH
            n_back += came_back
            cases.append(dict(order=order, seed=seed, target=X, q=i, delta=delta,
                              question=a["question"], gold=a["gold"],
                              base=b["pred"] if b else "", after=a["pred"], final=f["pred"],
                              r_base=b["rougeL_recall"] if b else float("nan"),
                              r_after=a["rougeL_recall"], r_final=f["rougeL_recall"]))
        rows.append(dict(order=order, seed=seed, target=X, n=len(after), n_came_back=int(n_back),
                         frac_came_back=n_back / len(after),
                         mean_delta=sum(f["rougeL_recall"] - a["rougeL_recall"] for a, f in zip(after, final)) / len(after)))

if not rows:
    sys.exit("No prediction files found. Check the path (expected e.g. merged\\results\\ABC_seed1\\step1_A\\pred_forget_A.jsonl).")

summ = pd.DataFrame(rows)
summ.to_csv(f"{out}/question_level_resurgence.csv", index=False)
print(f"=== QUESTION-LEVEL RESURGENCE (ROUGE-L up by >= {THRESH}) ===")
print(summ.groupby("target")[["n_came_back", "frac_came_back", "mean_delta"]].mean().round(3))
tot_back = int(summ.n_came_back.sum())
tot = int(summ.n.sum())
print(f"Total: {tot_back} of {tot} question checks came back ({tot_back / tot:.1%}).")

df = pd.DataFrame(cases)


def block(title, c):
    s = f"### {title}\n\n"
    s += f"- Run: {c.order} seed {c.seed}, request {c.target}, question #{c.q}\n"
    s += f"- Question: {c.question}\n- Gold answer: {c.gold}\n"
    if c.base:
        s += f"- Original model (ROUGE {c.r_base:.2f}): {c.base}\n"
    s += f"- Right after own deletion (ROUGE {c.r_after:.2f}): {c.after}\n"
    s += f"- After full sequence (ROUGE {c.r_final:.2f}): {c.final}\n\n"
    return s


md = "# Qualitative examples (auto-selected; check them before using)\n\n"
if tot_back:
    for _, c in df.sort_values("delta", ascending=False).head(2).iterrows():
        md += block("Largest single-question comeback", c)
# still partly answered after own deletion, then gone at the end (typical pattern)
typ = df[(df.r_after >= 0.5) & (df.r_final <= 0.25)].sort_values("delta").head(2)
for _, c in typ.iterrows():
    md += block("Partly answered after own deletion, gone after full sequence", c)
# unchanged and still answered well
still = df[(df.r_final >= 0.7)].head(1)
for _, c in still.iterrows():
    md += block("Still answered correctly at the end", c)
open(f"{out}/examples.md", "w", encoding="utf-8").write(md)
print(f"\nSaved {out}/examples.md and {out}/question_level_resurgence.csv")