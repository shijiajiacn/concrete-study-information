"""Fig1: chronological validation (training-period CV relative to error on later-published studies).
Fig6: three target-study records used by frozen-model corrections or by retraining:
(a) study-disjoint folds (R3), (b) later-published studies (T2 + MERF arm, same draws).
Built from saved results only; same palette as the other figures."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

V11 = Path(__file__).resolve().parents[1]
FIG = V11 / "figures"
GREY = "#8c8c8c"
S1, S2, S3, S4, S5 = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "axes.edgecolor": "#bdbdbd", "axes.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2,
    "axes.labelcolor": INK, "text.color": INK, "axes.grid": True, "grid.color": "#ececec",
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False,
})
t2 = json.loads((V11 / "results/t2_temporal_summary.json").read_text(encoding="utf-8"))["results"]
r3 = json.loads((V11 / "results/r3_retrain_summary.json").read_text(encoding="utf-8"))["results"]
CORP = ["BCCD", "SCM", "RACclean", "AACclean"]
LAB = ["BCCD", "SCM", "RACclean", "AACclean*"]

mf = json.loads((V11 / "results/merf_arm_summary.json").read_text(encoding="utf-8"))

fig, ax1 = plt.subplots(figsize=(3.6, 3.1))
x = np.arange(len(CORP)); w = 0.36
rnd = [t2[f"{c}|0.3"]["cv_random_rw"] / t2[f"{c}|0.3"]["future_rw"] for c in CORP]
std = [t2[f"{c}|0.3"]["cv_study_rw"] / t2[f"{c}|0.3"]["future_rw"] for c in CORP]
ax1.bar(x - w / 2 - 0.01, rnd, w, color=S1, label="Random 5-fold CV", edgecolor="white", linewidth=0.8)
ax1.bar(x + w / 2 + 0.01, std, w, color=S2, hatch="///", label="Study-disjoint 5-fold CV", edgecolor="white", linewidth=0.8)
ax1.axhline(1.0, color=INK, lw=1.0, ls="--", label="Future-study MSE")
for i in range(len(CORP)):
    ax1.text(x[i] - w / 2, rnd[i] + 0.03, f"{rnd[i]:.2f}", ha="center", fontsize=7, color=INK2)
    near = 0.85 < std[i] < 1.0   # keep the label off the dashed reference line
    ax1.text(x[i] + w / 2, std[i] - 0.1 if near else std[i] + 0.03, f"{std[i]:.2f}", ha="center", fontsize=7,
             color=INK2, bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none") if near else None)
ax1.set_xticks(x); ax1.set_xticklabels(LAB, fontsize=7.5)
ax1.set_ylabel("Training-period CV MSE / future MSE")
ax1.set_ylim(0, 1.75)
ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=7.5)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(FIG / f"Fig1_chronological_cv.{ext}", dpi=300, bbox_inches="tight")
plt.close(fig)

CORP2 = ["BCCD", "SCM", "AACclean", "RACclean"]
meth = [("B", "Scalar (frozen)", S1, ""), ("HGP", "Local field (frozen)", S2, "///"),
        ("HGB_retrain", "HGB retrained, no ID", GREY, "..."), ("MERF_retrain", "MERF retrained, study ID", S4, "xx"),
        ("GPB_retrain", "GPBoost retrained, study ID", S3, "\\\\\\")]
fig, (axa, axb) = plt.subplots(1, 2, figsize=(7.6, 3.2), sharey=True)
x2 = np.arange(len(CORP2))
for ax, src, title, ms in ((axa, {c: r3[c]["3"] for c in CORP2}, "(a) Study-disjoint folds", [m for m in meth if m[0] != "MERF_retrain"]),
                           (axb, mf["T2_primary_k3"], "(b) Later-published studies", meth)):
    w2 = 0.8 / len(ms)
    for j, (key, lab, col, hat) in enumerate(ms):
        vals = [100 * src[c][key] / src[c]["base"] for c in CORP2]
        ax.bar(x2 + (j - (len(ms) - 1) / 2) * w2, vals, w2 - 0.02, color=col, hatch=hat, label=lab, edgecolor="white", linewidth=0.8)
    ax.set_xticks(x2); ax.set_xticklabels(["BCCD", "SCM", "AACclean", "RACclean"] if ax is axa else ["BCCD", "SCM", "AACclean*", "RACclean"])
    ax.set_title(title, loc="left")
axa.set_ylabel("MSE, % of uncorrected study-disjoint")
axa.set_ylim(0, 75)
h, l = axb.get_legend_handles_labels()
fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=3, fontsize=7.5, frameon=False)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(FIG / f"Fig6_equal_information.{ext}", dpi=300, bbox_inches="tight")
print("Fig1 and Fig6 written")
