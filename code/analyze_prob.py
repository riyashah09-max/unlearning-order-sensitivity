"""Answer-probability version of the analysis (CPU only).
Usage (after analyze.py has created analysis/all_steps_long.csv):
    python analyze_prob.py
"""
import pandas as pd

df = pd.read_csv("analysis/all_steps_long.csv")
ORDERS = ["ABC", "ACB", "BAC", "BCA", "CAB", "CBA"]
CONDS = ORDERS + ["JOINT"]
SETS = ["forget_A", "forget_B", "forget_C", "retain_sub", "real_authors", "world_facts"]

last = df[df.step == df.groupby(["order", "seed"]).step.transform("max")]
final = last.pivot_table(index=["order", "seed"], columns="set", values="prob")[SETS]
print("=== FINAL answer probability, mean over seeds ===")
print(final.groupby("order").mean().reindex(CONDS).round(3))
print("\n=== FINAL answer probability, std over seeds ===")
print(final.groupby("order").std().reindex(CONDS).round(3))

rows = []
for (order, seed), g in df[df.order.isin(ORDERS)].groupby(["order", "seed"]):
    fin = g[g.step == g.step.max()]
    for X in "ABC":
        a = g[(g.deleted == X) & (g.set == f"forget_{X}")]
        f = fin[fin.set == f"forget_{X}"]
        if len(a) and len(f):
            rows.append(dict(order=order, seed=seed, target=X, position=int(a.step.iloc[0]),
                             after=a.prob.iloc[0], final=f.prob.iloc[0], resurgence=f.prob.iloc[0] - a.prob.iloc[0]))
r = pd.DataFrame(rows)
r.to_csv("analysis/resurgence_prob.csv", index=False)
nl = r[r.position < 3]
print("\n=== RESURGENCE in answer probability (non-last requests) ===")
print(nl.pivot_table(index="order", columns="target", values="resurgence").round(3))
print("mean:", round(nl.resurgence.mean(), 4), "| max:", round(nl.resurgence.max(), 4),
      "| share > +0.02:", round((nl.resurgence > 0.02).mean(), 3))
print("\n=== BY DELETION POSITION ===")
print(r.groupby("position")[["after", "final"]].mean().round(3))
print("\nNote: absolute probabilities on real_authors/world_facts are low by construction "
      "(short gold answers vs. free-form generation); compare conditions, not the raw level.")