"""Publication-style figures for the report (CPU only).

Usage (from the folder that contains analyze.py, after analyze.py has run):
    python make_figures.py merged\\results

Writes PNG (300 dpi) and PDF to analysis/figs/:
  fig1_position_effect      (a) final forget score by position, per request  (b) final score by order and request
  fig2_trajectories         every order step by step, with the deletion step marked
  fig3_tradeoff             forgetting vs retained utility, all runs, JOINT and original model
  fig4_strip                every run's final score by position (seeds and orders visible)
  fig5_question_changes     distribution of per-question change after the own-deletion step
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
from matplotlib.patches import Rectangle

root = sys.argv[1] if len(sys.argv) > 1 else "results"
out = os.path.join("analysis", "figs")
os.makedirs(out, exist_ok=True)

plt.rcParams.update({
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 7.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight", "axes.grid": True,
    "grid.alpha": 0.25, "grid.linewidth": 0.5,
})
ORDERS = ["ABC", "ACB", "BAC", "BCA", "CAB", "CBA"]
REQ = "ABC"
RC = {"A": "#0072B2", "B": "#D55E00", "C": "#009E73"}                 # request colours (colour-blind safe)
OC = dict(zip(ORDERS, ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02"]))
ROW_LABEL = {1: "1st", 2: "2nd", 3: "3rd"}

df = pd.read_csv("analysis/all_steps_long.csv")
base = {}
bp = os.path.join(root, "base_calibration", "metrics.json")
if os.path.exists(bp):
    base = {k: v["rougeL_recall"] for k, v in json.load(open(bp))["metrics"].items()}
else:
    print("note: base_calibration/metrics.json not found; original-model points are skipped")


def save(fig, name):
    fig.savefig(os.path.join(out, name + ".png"))
    fig.savefig(os.path.join(out, name + ".pdf"))
    plt.close(fig)
    print("saved", name)


# ---------------------------------------------------------------- derived tables
rows = []
for (o, s), g in df[df.order.isin(ORDERS)].groupby(["order", "seed"]):
    fin = g[g.step == g.step.max()]
    for X in REQ:
        a = g[(g.deleted == X) & (g.set == f"forget_{X}")]
        f = fin[fin.set == f"forget_{X}"]
        if len(a) and len(f):
            rows.append(dict(order=o, seed=s, target=X, position=int(a.step.iloc[0]),
                             after=a.rouge.iloc[0], final=f.rouge.iloc[0]))
r = pd.DataFrame(rows)
last = df[df.step == df.groupby(["order", "seed"]).step.transform("max")]
fin_run = last.pivot_table(index=["order", "seed"], columns="set", values="rouge")
fin_run["forget_mean"] = fin_run[["forget_A", "forget_B", "forget_C"]].mean(axis=1)
joint_forget = fin_run.xs("JOINT", level="order")["forget_mean"].mean() if "JOINT" in fin_run.index.get_level_values("order") else None

# ---------------------------------------------------------------- fig 1
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.5), gridspec_kw={"width_ratios": [1, 1.05]})
for X in REQ:
    sub = r[r.target == X].groupby(["position", "seed"]).final.mean().unstack("seed")
    ax1.errorbar(sub.index, sub.mean(axis=1), yerr=sub.std(axis=1), marker="o", ms=4, lw=1.3, capsize=2,
                 color=RC[X], label=f"request {X}")
m = r.groupby(["position", "seed"]).final.mean().unstack("seed")
ax1.plot(m.index, m.mean(axis=1), "-", color="black", lw=2.4, alpha=0.55, label="mean of A, B, C")
aft = r.groupby(["position", "seed"]).after.mean().unstack("seed")
ax1.plot(aft.index, aft.mean(axis=1), "--", color="black", lw=1, label="right after own deletion")
if joint_forget is not None:
    ax1.axhline(joint_forget, color="gray", ls=":", lw=1.3)
    ax1.text(3.04, joint_forget, "JOINT", va="center", ha="left", fontsize=7.5, color="gray")
if base:
    b = np.mean([base[f"forget_{x}"] for x in REQ])
    ax1.axhline(b, color="black", ls=":", lw=0.8, alpha=0.5)
    ax1.text(3.04, b, "original", va="center", ha="left", fontsize=7.5, color="black", alpha=0.6)
ax1.set_xticks([1, 2, 3]); ax1.set_xticklabels([ROW_LABEL[i] for i in (1, 2, 3)])
ax1.set_xlim(0.8, 3.45)
ax1.set_xlabel("position of the request in the sequence")
ax1.set_ylabel("forget-set ROUGE-L (lower = more forgotten)")
ax1.set_title("(a) Later-deleted requests end lower", loc="left")
ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False, fontsize=7, columnspacing=1.0, handlelength=1.6)

mat = r.pivot_table(index="order", columns="target", values="final", aggfunc="mean").reindex(ORDERS)[list(REQ)]
im = ax2.imshow(mat.values, cmap="viridis", aspect="auto", vmin=mat.values.min() - 0.02, vmax=mat.values.max() + 0.02)
ax2.grid(False)
for i, o in enumerate(ORDERS):
    for j, X in enumerate(REQ):
        v = mat.values[i, j]
        ax2.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                 color="white" if v < (mat.values.min() + mat.values.max()) / 2 else "black")
        if o[-1] == X:
            ax2.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="red", lw=1.8))
ax2.set_xticks(range(3)); ax2.set_xticklabels(list(REQ)); ax2.set_yticks(range(6)); ax2.set_yticklabels(ORDERS)
ax2.set_xlabel("request"); ax2.set_ylabel("order")
ax2.set_title("(b) Final score by order (red = deleted last)", loc="left")
cb = fig.colorbar(im, ax=ax2, shrink=0.85, pad=0.02); cb.ax.tick_params(labelsize=7)
fig.tight_layout(); save(fig, "fig1_position_effect")

# ---------------------------------------------------------------- fig 2
panels = ORDERS + ["JOINT"]
fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.6), sharey=True)
for ax, o in zip(axes.flat, panels):
    sub = df[df.order == o]
    n_steps = 1 if o == "JOINT" else 3
    xs = list(range(0, n_steps + 1))
    for X in REQ:
        mean, lo, hi = [], [], []
        for k in xs:
            if k == 0:
                v = [base.get(f"forget_{X}", np.nan)] * 3
            else:
                v = sub[(sub.step == k) & (sub.set == f"forget_{X}")].rouge.values
            mean.append(np.mean(v)); lo.append(np.min(v)); hi.append(np.max(v))
        ax.fill_between(xs, lo, hi, color=RC[X], alpha=0.18, lw=0)
        ax.plot(xs, mean, "-", color=RC[X], lw=1.3)
        own = 1 if o == "JOINT" else o.index(X) + 1
        ax.plot([own], [mean[own]], "o", color=RC[X], ms=5, mec="black", mew=0.8, zorder=5)
    labels = ["orig"] + (["A+B+C"] if o == "JOINT" else list(o))
    ax.set_xticks(xs); ax.set_xticklabels(labels)
    ax.set_title(o, fontsize=8.5, pad=2)
    ax.set_ylim(0.2, 0.9)
last_ax = axes.flat[7]
last_ax.axis("off")
for X in REQ:
    last_ax.plot([], [], "-", color=RC[X], label=f"request {X}")
last_ax.plot([], [], "o", color="white", mec="black", label="own deletion step")
last_ax.legend(loc="center", frameon=False, fontsize=8)
for ax in axes[:, 0]:
    ax.set_ylabel("forget ROUGE-L")
fig.supxlabel("unlearning step (letter = request deleted at that step); band = min-max over 3 seeds", fontsize=8)
fig.tight_layout(); save(fig, "fig2_trajectories")

# ---------------------------------------------------------------- fig 3
orig = {k: base.get(k) for k in ("retain_sub", "real_authors")}
orig_forget = np.mean([base[f"forget_{x}"] for x in REQ]) if base else None
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5), sharex=True)
for ax, ycol, title in zip(axes, ["retain_sub", "real_authors"],
                           ["(a) retain sample", "(b) real_authors (independent)"]):
    for o in ORDERS + ["JOINT"]:
        d = fin_run.xs(o, level="order")
        c = OC.get(o, "black")
        mk = "D" if o == "JOINT" else "o"
        ax.scatter(d["forget_mean"], d[ycol], s=14, color=c, alpha=0.5, marker=mk)
        ax.scatter(d["forget_mean"].mean(), d[ycol].mean(), s=55 if o != "JOINT" else 70, color=c, marker=mk,
                   edgecolor="black", linewidth=0.8, label=o, zorder=4)
    if orig_forget is not None and orig.get(ycol) is not None:
        ax.scatter([orig_forget], [orig[ycol]], marker="*", s=130, color="gold", edgecolor="black", zorder=5,
                   label="original model")
    ax.set_xlabel("mean forget ROUGE-L of A, B, C\n(lower = more forgotten)")
    ax.set_ylabel(f"{ycol.replace('_', ' ')} ROUGE-L\n(higher = better kept)")
    ax.set_title(title, loc="left")
axes[1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=7.5, title="condition", title_fontsize=8)
fig.tight_layout(); save(fig, "fig3_tradeoff")

# ---------------------------------------------------------------- fig 4
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), sharey=True)
for ax, X in zip(axes, REQ):
    sub = r[r.target == X]
    for pos in (1, 2, 3):
        ps = sub[sub.position == pos]
        ords = sorted(ps.order.unique())
        for k, o in enumerate(ords):
            d = ps[ps.order == o]
            x = pos + (-0.12 if k == 0 else 0.12) + np.linspace(-0.04, 0.04, len(d))
            ax.scatter(x, d.final, s=16, color=OC[o], edgecolor="black", linewidth=0.4, zorder=3,
                       label=o if X == "A" else None)
        ax.hlines(ps.final.mean(), pos - 0.3, pos + 0.3, color="black", lw=1.2, zorder=2)
    ax.set_xticks([1, 2, 3]); ax.set_xticklabels([ROW_LABEL[i] for i in (1, 2, 3)])
    ax.set_title(f"request {X}", loc="left"); ax.set_xlabel("position")
axes[0].set_ylabel("final forget ROUGE-L")
h, l = axes[0].get_legend_handles_labels()
seen = dict(zip(l, h))
fig.legend(seen.values(), seen.keys(), loc="lower center", ncol=6, frameon=False, fontsize=7.5,
           title="order (3 dots = 3 seeds; line = mean)", title_fontsize=7.5, bbox_to_anchor=(0.5, -0.12))
fig.tight_layout(); save(fig, "fig4_strip")

# ---------------------------------------------------------------- fig 5 (question level)
def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


dr, dp = [], []
for d in sorted(glob.glob(os.path.join(root, "[A-C][A-C][A-C]_seed*"))):
    m_ = re.match(r"([ABC]{3})_seed(\d+)$", os.path.basename(d))
    if not m_:
        continue
    order = m_.group(1)
    for k, X in enumerate(order[:2], 1):
        p1 = os.path.join(d, f"step{k}_{X}", f"pred_forget_{X}.jsonl")
        p2 = os.path.join(d, f"step3_{order[2]}", f"pred_forget_{X}.jsonl")
        if os.path.exists(p1) and os.path.exists(p2):
            for a, f in zip(load(p1), load(p2)):
                dr.append(f["rougeL_recall"] - a["rougeL_recall"])
                dp.append(f["answer_prob"] - a["answer_prob"])
if dr:
    dr, dp = np.array(dr), np.array(dp)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.7))
    ax1.hist(dr, bins=np.arange(-1, 1.001, 0.05), color="#4c72b0", edgecolor="white", linewidth=0.4)
    ax1.axvline(0, color="black", lw=0.8); ax1.axvline(0.3, color="red", ls="--", lw=1)
    n3 = int((dr >= 0.3).sum())
    ax1.text(0.97, 0.95, f"change >= +0.3:\n{n3} of {len(dr)} ({n3 / len(dr):.1%})", transform=ax1.transAxes,
             ha="right", va="top", fontsize=7.5, color="red")
    ax1.set_xlabel("ROUGE-L: final minus right-after-own-deletion"); ax1.set_ylabel("question checks")
    ax1.set_title("(a) ROUGE-L", loc="left")
    ax2.hist(dp, bins=np.arange(-1, 1.001, 0.05), color="#55a868", edgecolor="white", linewidth=0.4)
    ax2.axvline(0, color="black", lw=0.8); ax2.axvline(0.1, color="red", ls="--", lw=1)
    n1 = int((dp >= 0.1).sum())
    ax2.text(0.97, 0.95, f"change >= +0.1:\n{n1} of {len(dp)} ({n1 / len(dp):.1%})", transform=ax2.transAxes,
             ha="right", va="top", fontsize=7.5, color="red")
    ax2.set_xlabel("answer probability: final minus right-after-own-deletion")
    ax2.set_title("(b) answer probability", loc="left")
    fig.tight_layout(); save(fig, "fig5_question_changes")
else:
    print("no prediction files found: fig5 skipped")
print("\nAll figures are in", out)