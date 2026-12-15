"""Order-sensitivity analysis for sequential GradDiff unlearning.

Usage (from the folder that contains results/):
    pip install pandas numpy matplotlib
    python analyze.py results

Reads results/<ORDER>_seed<N>/step<k>_<X>/metrics.json and writes tables (CSV) and figures (PNG) to analysis/.
All scores are ROUGE-L recall unless a column says otherwise.
"""
import glob
import json
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root = sys.argv[1] if len(sys.argv) > 1 else "results"
out = "analysis"
os.makedirs(out, exist_ok=True)

SETS = ["forget_A", "forget_B", "forget_C", "retain_sub", "real_authors", "world_facts"]
UTIL = ["retain_sub", "real_authors", "world_facts"]
ORDERS = ["ABC", "ACB", "BAC", "BCA", "CAB", "CBA"]
CONDS = ORDERS + ["JOINT"]

# ---------------------------------------------------------------- load
rows = []
for d in sorted(glob.glob(os.path.join(root, "*_seed*"))):
    m = re.match(r"(.+)_seed(\d+)$", os.path.basename(d))
    if not m or not os.path.isdir(d):
        continue
    order, seed = m.group(1), int(m.group(2))
    for sd in sorted(glob.glob(os.path.join(d, "step*"))):
        sm = re.match(r"step(\d+)_(.+)$", os.path.basename(sd))
        p = os.path.join(sd, "metrics.json")
        if not sm or not os.path.exists(p):
            continue
        for s, v in json.load(open(p))["metrics"].items():
            rows.append(dict(order=order, seed=seed, step=int(sm.group(1)), deleted=sm.group(2),
                             set=s, rouge=v["rougeL_recall"], prob=v["answer_prob"]))
df = pd.DataFrame(rows)
if df.empty:
    sys.exit(f"No results found under {root}/. Run this from the folder that contains {root}/.")
df.to_csv(f"{out}/all_steps_long.csv", index=False)

# completeness table: which (condition, seed) runs have a finished last step
exp_steps = {o: 3 for o in ORDERS}
exp_steps["JOINT"] = 1
have = df.groupby(["order", "seed"]).step.max().unstack("seed")
print("=== COMPLETENESS (last finished step per run; sequential needs 3, JOINT needs 1) ===")
print(have.reindex(CONDS))
bad = [(o, s) for o in have.index for s in have.columns
       if pd.isna(have.loc[o, s]) or have.loc[o, s] != exp_steps.get(o, 3)]
if bad:
    print("\nWARNING incomplete or missing runs:", bad)
seeds = sorted(df.seed.unique())
print("seeds found:", seeds)

# ---------------------------------------------------------------- final state
last = df[df.step == df.groupby(["order", "seed"]).step.transform("max")]
final = last.pivot_table(index=["order", "seed"], columns="set", values="rouge")[SETS]
final.to_csv(f"{out}/final_state.csv")

summ = final.groupby("order").agg(["mean", "std"]).reindex(CONDS)
summ.to_csv(f"{out}/final_state_mean_std.csv")
print("\n=== FINAL STATE, mean over seeds (ROUGE-L recall) ===")
print(final.groupby("order").mean().reindex(CONDS).round(3))
print("\n=== FINAL STATE, std over seeds ===")
print(final.groupby("order").std().reindex(CONDS).round(3))

# ---------------------------------------------------------------- resurgence
res = []
for (order, seed), g in df[df.order.isin(ORDERS)].groupby(["order", "seed"]):
    fin = g[g.step == g.step.max()]
    for X in "ABC":
        after = g[(g.deleted == X) & (g.set == f"forget_{X}")]
        f = fin[fin.set == f"forget_{X}"]
        if len(after) and len(f):
            pos = int(after.step.iloc[0])
            res.append(dict(order=order, seed=seed, target=X, position=pos,
                            after_own_deletion=after.rouge.iloc[0], final=f.rouge.iloc[0],
                            resurgence=f.rouge.iloc[0] - after.rouge.iloc[0]))
res = pd.DataFrame(res)
res.to_csv(f"{out}/resurgence.csv", index=False)
res_nl = res[res.position < 3]  # the request deleted last has nothing after it
print("\n=== RESURGENCE: final minus right-after-own-deletion (positive = answer came back) ===")
print("Requests deleted last are excluded (nothing follows them).")
print(res_nl.pivot_table(index="order", columns="target", values="resurgence", aggfunc="mean").round(3))
print("overall mean resurgence:", round(res_nl.resurgence.mean(), 4),
      "| max:", round(res_nl.resurgence.max(), 4),
      "| share of cases > +0.02:", round((res_nl.resurgence > 0.02).mean(), 3))

# ---------------------------------------------------------------- position (recency) check
pos = res.groupby("position").agg(after_own_deletion=("after_own_deletion", "mean"),
                                  final=("final", "mean"), n=("final", "size"))
pos.to_csv(f"{out}/by_deletion_position.csv")
print("\n=== BY POSITION OF OWN DELETION (1 = first, 3 = last), mean over orders/seeds/targets ===")
print(pos.round(3))

# ---------------------------------------------------------------- order spread vs seed spread
fo = final.reset_index()
fo = fo[fo.order.isin(ORDERS)]
spread = []
for s in SETS:
    per_seed_range = fo.groupby("seed")[s].agg(lambda x: x.max() - x.min())
    per_seed_std = fo.groupby("seed")[s].std(ddof=1)
    seed_std = fo.groupby("order")[s].std(ddof=1)
    spread.append(dict(metric=s,
                       order_range=per_seed_range.mean(),
                       order_std=per_seed_std.mean(),
                       seed_std=seed_std.mean(),
                       ratio_order_std_over_seed_std=per_seed_std.mean() / seed_std.mean()
                       if seed_std.mean() and not np.isnan(seed_std.mean()) else np.nan,
                       n_seeds=fo.seed.nunique()))
spread = pd.DataFrame(spread)
spread.to_csv(f"{out}/order_vs_seed_spread.csv", index=False)
print("\n=== ORDER SPREAD vs SEED SPREAD (final ROUGE-L) ===")
print(spread.round(3).to_string(index=False))
print("Rule: if order_std is not clearly larger than seed_std, report no measurable order effect.")
print("With 2-3 seeds this is descriptive only, not a significance test.")

# ---------------------------------------------------------------- joint vs sequential
if "JOINT" in final.index.get_level_values("order"):
    j = final.xs("JOINT", level="order").mean()
    s = final[final.index.get_level_values("order").isin(ORDERS)].mean()
    cmp_ = pd.DataFrame({"joint": j, "sequential_mean": s, "diff_joint_minus_seq": j - s})
    cmp_.to_csv(f"{out}/joint_vs_sequential.csv")
    print("\n=== JOINT vs SEQUENTIAL (mean over seeds) ===")
    print(cmp_.round(3))
    print("Forgetting levels are not matched, so this is a trade-off, not 'joint is better'.")

# ---------------------------------------------------------------- figures
# (a) resurgence heatmap: order x target, mean over seeds; last-deleted cells are masked
hm = res.pivot_table(index="order", columns="target", values="resurgence", aggfunc="mean").reindex(ORDERS)
mask = res.pivot_table(index="order", columns="target", values="position", aggfunc="mean").reindex(ORDERS) == 3
hm_plot = hm.where(~mask)
lim = max(0.05, np.nanmax(np.abs(hm_plot.values)))
fig, ax = plt.subplots(figsize=(4.5, 4))
im = ax.imshow(hm_plot.values.astype(float), cmap="RdBu_r", vmin=-lim, vmax=lim)
ax.set_xticks(range(3)); ax.set_xticklabels(list("ABC"))
ax.set_yticks(range(len(ORDERS))); ax.set_yticklabels(ORDERS)
for i in range(len(ORDERS)):
    for k in range(3):
        v = hm_plot.values[i, k]
        ax.text(k, i, "last" if np.isnan(v) else f"{v:+.2f}", ha="center", va="center", fontsize=9)
ax.set_xlabel("target request"); ax.set_ylabel("order")
ax.set_title("Resurgence (final - after own deletion)\nred = answer came back")
fig.colorbar(im, ax=ax, shrink=0.8)
fig.tight_layout(); fig.savefig(f"{out}/fig_a_resurgence_heatmap.png", dpi=200); plt.close(fig)

# (b) utility after the full run, by condition, with seed error bars
means = final.groupby("order").mean().reindex(CONDS)
stds = final.groupby("order").std().reindex(CONDS).fillna(0)
fig, ax = plt.subplots(figsize=(8, 4))
w = 0.26
for i, u in enumerate(UTIL):
    ax.bar(np.arange(len(CONDS)) + (i - 1) * w, means[u], w, yerr=stds[u], capsize=2, label=u)
ax.set_xticks(range(len(CONDS))); ax.set_xticklabels(CONDS)
ax.set_ylabel("ROUGE-L recall"); ax.set_ylim(0, 1)
ax.set_title(f"Utility after the full sequence (mean +/- std over {len(seeds)} seeds)")
ax.legend(fontsize=8); fig.tight_layout()
fig.savefig(f"{out}/fig_b_utility_by_condition.png", dpi=200); plt.close(fig)

# (c) order spread vs seed spread
fig, ax = plt.subplots(figsize=(8, 4))
x = np.arange(len(SETS))
ax.bar(x - 0.2, spread.order_std, 0.4, label="order spread (std across 6 orders)")
ax.bar(x + 0.2, spread.seed_std.fillna(0), 0.4, label="seed spread (std across seeds)")
ax.set_xticks(x); ax.set_xticklabels(SETS, rotation=20)
ax.set_ylabel("std of final ROUGE-L"); ax.set_title("Order spread vs seed spread")
ax.legend(fontsize=8); fig.tight_layout()
fig.savefig(f"{out}/fig_c_order_vs_seed_spread.png", dpi=200); plt.close(fig)

print(f"\nSaved tables and 3 figures in {out}/")