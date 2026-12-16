"""Build the four v11 main-text figures from saved results only (no computation of new models).

Fig2: matched-record MSE ladder (A, B, HGP-Cal, three retrained comparators), HGB, study-equal.
Fig3: matched MSE by available non-identical mate count m.
Fig5: paired calibration risk vs budget k: uncorrected, scalar observed, scalar training curve, HGP observed.
Fig4: (a) training-only residual variance decomposition; (b) interval coverage by mate count m.

Categorical colours: reference palette slots 1-5 in fixed order (validated adjacent-pair order);
hatching gives a secondary, colour-independent encoding for print.
"""
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

V11 = Path(__file__).resolve().parents[1]
BASE = V11.parent
FIG = V11 / "figures"
FIG.mkdir(exist_ok=True)
CORPORA = ["BCCD", "SCM", "AACclean", "RACclean"]
BINS = ["1", "2", "3", "4-5", "6-10", ">10"]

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

ec = json.loads((V11 / "results/ec_matched_summary.json").read_text(encoding="utf-8"))
strata = json.loads((V11 / "results/ed_matched_m_strata.json").read_text(encoding="utf-8"))
cal = json.loads((BASE / "v10_working/results/hgp_calibration_v10_summary.json").read_text(encoding="utf-8"))["random_budget_calibration"]
reml = json.loads((BASE / "v10_working/results/hgp_reml_summary.json").read_text(encoding="utf-8"))
c12 = {(r["dataset"], int(r["k"])): r for r in csv.DictReader(open(BASE / "v8_delivery/evidence/C1_C2_summary.csv"))
       if r["family"] == "HGB" and r["dedup"] == "True"}


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------- Fig 1 ----------------
series = [("A", "A  study-disjoint", GREY, ""), ("B", "B  scalar correction", S1, ""),
          ("HGP", "HGP  local-field correction", S2, ""), ("C_HGB", "C  retrained HGB (no study ID)", S3, "///"),
          ("C_MERF", "C  retrained MERF (study ID)", S4, "///"), ("C_GPB", "C  retrained GPBoost (study ID)", S5, "///")]
fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.6))
for ax, ds in zip(axes, CORPORA):
    se = ec[f"{ds}|excluded_mates|all_rows_no_GPB"]["study_equal"]
    sg = ec[f"{ds}|excluded_mates|GPB_common"]["study_equal"]
    vals = [se[k] if k != "C_GPB" else sg[k] for k, *_ in series]
    x = np.arange(len(vals))
    for xi, v, (_, lab, col, h) in zip(x, vals, series):
        ax.bar(xi, v, width=0.78, color=col, hatch=h, edgecolor="white", linewidth=0.8, label=lab)
    ax.set_title(ds, color=INK)
    ax.set_xticks([])
    ax.set_ylim(0, max(vals) * 1.12)
    ax.text(0, vals[0] * 1.02, f"{vals[0]:.0f}", ha="center", va="bottom", fontsize=7, color=INK2)
    ax.text(2, vals[2] * 1.02, f"{vals[2]:.0f}", ha="center", va="bottom", fontsize=7, color=INK2)
axes[0].set_ylabel("Study-equal MSE (MPa$^2$)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.13), fontsize=7.5)
fig.tight_layout(rect=(0, 0.08, 1, 1))
save(fig, "Fig2_matched_ladder")

# ---------------- Fig 2 ----------------
fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.5), sharex=True)
lines = [("B", "B scalar", S1, "o", "-"), ("HGP", "HGP local field", S2, "s", "-"),
         ("C_HGB", "C HGB (no ID)", S3, "^", "--"), ("C_MERF", "C MERF (study ID)", S4, "D", "--")]
for ax, ds in zip(axes, CORPORA):
    rows = {r["m_bin"]: r for r in strata if r["dataset"] == ds and r["variant"] == "excluded_mates"}
    xs = [i for i, b in enumerate(BINS) if b in rows]
    for key, lab, col, mk, ls in lines:
        ax.plot(xs, [rows[BINS[i]][key] for i in xs], color=col, marker=mk, ms=4, lw=1.6, ls=ls, label=lab)
    ax.set_title(ds)
    ax.set_xticks(range(len(BINS)))
    ax.set_xticklabels(BINS, fontsize=7)
    ax.set_ylim(bottom=0)
    for i in xs:
        ax.text(i, 0.02, f"{rows[BINS[i]]['studies']}", transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=6, color=INK2)
axes[0].set_ylabel("Study-equal MSE (MPa$^2$)")
fig.supxlabel("Available non-identical same-study records, m (numbers: contributing studies)", fontsize=8)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.12), fontsize=7.5)
fig.tight_layout(rect=(0, 0.06, 1, 1))
save(fig, "Fig3_mate_strata")

# ---------------- Fig 3 ----------------
K = [1, 2, 3, 5]
fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.5), sharex=True)
for ax, ds in zip(axes, CORPORA):
    base = [cal[ds][str(k)]["base_MSE"] for k in K]
    blup = [cal[ds][str(k)]["blup_MSE"] for k in K]
    hgp = [cal[ds][str(k)]["hgp_MSE"] for k in K]
    th = [float(c12[(ds, k)]["theory_MSE"]) for k in K]
    lo = [cal[ds][str(k)]["hgp_MSE_CI95"][0] for k in K]
    hi = [cal[ds][str(k)]["hgp_MSE_CI95"][1] for k in K]
    ax.plot(K, base, color=GREY, lw=1.4, ls=":", marker="o", ms=3.5, label="Uncorrected (same rows)")
    ax.plot(K, th, color=S1, lw=1.2, ls="--", label="Scalar, training-derived curve")
    ax.plot(K, blup, color=S1, lw=1.8, marker="o", ms=4, label="Scalar, observed")
    ax.fill_between(K, lo, hi, color=S2, alpha=0.15, lw=0)
    ax.plot(K, hgp, color=S2, lw=1.8, marker="s", ms=4, label="HGP, observed (95% CI)")
    ax.set_title(ds)
    ax.set_xticks(K)
    ax.set_ylim(0, max(max(base), max(hi)) * 1.06)
axes[0].set_ylabel("Study-equal MSE (MPa$^2$)")
fig.supxlabel("Calibration records from the target study, k (random selection)", fontsize=8)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.12), fontsize=7.5)
fig.tight_layout(rect=(0, 0.06, 1, 1))
save(fig, "Fig5_calibration")

# ---------------- Fig 4 ----------------
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"width_ratios": [1, 1.25]})
x = np.arange(4)
t0 = np.array([reml[f"{d}_HGB"]["tau0_sq_median"] for d in CORPORA])
t1 = np.array([reml[f"{d}_HGB"]["tau1_sq_median"] for d in CORPORA])
s2 = np.array([reml[f"{d}_HGB"]["sigma_eps2_median"] for d in CORPORA])
ell = [reml[f"{d}_HGB"]["ell_median"] for d in CORPORA]
a.bar(x, t0, 0.62, color=S1, edgecolor="white", linewidth=1.5, label=r"$\tau_0^2$ study offset")
a.bar(x, t1, 0.62, bottom=t0, color=S2, edgecolor="white", linewidth=1.5, label=r"$\tau_1^2$ local field")
a.bar(x, s2, 0.62, bottom=t0 + t1, color=GREY, edgecolor="white", linewidth=1.5, label=r"$\sigma_\varepsilon^2$ short-range")
for xi, tot, l_ in zip(x, t0 + t1 + s2, ell):
    a.text(xi, tot + 6, rf"$\ell$={l_:.2f}", ha="center", va="bottom", fontsize=7, color=INK2)
a.set_xticks(x)
a.set_xticklabels(CORPORA, fontsize=7.5)
a.set_ylabel("Median variance (MPa$^2$)")
a.set_ylim(0, (t0 + t1 + s2).max() * 1.15)
a.set_title("(a) Training-only residual components")
a.legend(fontsize=7, loc="upper left")
cols = dict(zip(CORPORA, [S1, S2, S3, S4]))
mks = dict(zip(CORPORA, ["o", "s", "^", "D"]))
for ds in CORPORA:
    rows = {r["m_bin"]: r for r in strata if r["dataset"] == ds and r["variant"] == "excluded_mates"}
    xs = [i for i, bb in enumerate(BINS) if bb in rows]
    b.plot(xs, [100 * rows[BINS[i]]["hgp_cov"] for i in xs], color=cols[ds], marker=mks[ds], ms=4, lw=1.6, label=ds)
b.axhline(95, color=INK2, lw=0.9, ls="--", label="nominal 95%")
b.set_xticks(range(len(BINS)))
b.set_xticklabels(BINS, fontsize=7.5)
b.set_xlabel("Available non-identical same-study records, m")
b.set_ylabel("Empirical coverage (%)")
b.set_ylim(80, 100.5)
b.set_title("(b) Coverage of LOO-studentized 95% intervals")
b.legend(fontsize=7, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.2), handlelength=1.6, columnspacing=0.8)
fig.tight_layout()
save(fig, "Fig4_components_coverage")
print("figures written")
