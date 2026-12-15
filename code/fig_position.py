"""Figure d: forgetting vs position of a request in the sequence.
Usage (after analyze.py): python fig_position.py
Reads analysis/all_steps_long.csv, writes analysis/fig_d_position_effect.png and analysis/position_table.csv
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("analysis/all_steps_long.csv")
ORDERS = ["ABC", "ACB", "BAC", "BCA", "CAB", "CBA"]

rows = []
for (o, s), g in df[df.order.isin(ORDERS)].groupby(["order", "seed"]):
    fin = g[g.step == g.step.max()]
    for X in "ABC":
        a = g[(g.deleted == X) & (g.set == f"forget_{X}")]
        f = fin[fin.set == f"forget_{X}"]
        if len(a) and len(f):
            rows.append(dict(order=o, seed=s, target=X, position=int(a.step.iloc[0]),
                             after=a.rouge.iloc[0], final=f.rouge.iloc[0]))
r = pd.DataFrame(rows)

last = df[df.step == df.groupby(["order", "seed"]).step.transform("max")]
j = last[(last.order == "JOINT") & last.set.isin(["forget_A", "forget_B", "forget_C"])]
joint_mean = j.groupby("seed").rouge.mean().mean() if len(j) else None

fin_ps = r.groupby(["position", "seed"]).final.mean().unstack("seed")
aft_ps = r.groupby(["position", "seed"]).after.mean().unstack("seed")
tab = pd.DataFrame({"after_own_deletion": aft_ps.mean(axis=1), "final_mean": fin_ps.mean(axis=1),
                    "final_std_over_seeds": fin_ps.std(axis=1)})
tab.to_csv("analysis/position_table.csv")
print(tab.round(3))

fig, ax = plt.subplots(figsize=(5.8, 4))
ax.errorbar(fin_ps.index, fin_ps.mean(axis=1), yerr=fin_ps.std(axis=1), marker="o", capsize=3,
            label="after the full sequence")
ax.plot(aft_ps.index, aft_ps.mean(axis=1), marker="s", linestyle="--", label="right after own deletion")
if joint_mean is not None:
    ax.axhline(joint_mean, color="gray", linestyle=":", label="JOINT (final, mean of A/B/C)")
ax.set_xticks([1, 2, 3]); ax.set_xticklabels(["1st", "2nd", "3rd"])
ax.set_xlabel("position of the request in the sequence")
ax.set_ylabel("forget-set ROUGE-L recall (lower = forgotten)")
ax.set_title("Later-deleted requests end lower; no resurgence")
ax.legend(fontsize=8); fig.tight_layout()
fig.savefig("analysis/fig_d_position_effect.png", dpi=200)
print("saved analysis/fig_d_position_effect.png")