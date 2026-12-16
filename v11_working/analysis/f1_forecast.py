"""F1 (PREREG_v11_EXT.md): label-free forecast of seen-study matched accuracy.
Forecasts use training-only variance components and mate positions only.
Reuses v7 matched rows, v10 REML parameters and v5 saved random-split predictions."""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
import json
import time
import concurrent.futures
import numpy as np
from scipy.spatial.distance import cdist
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import spearmanr

from common import (V5, V6, V7, V10, OUT, PRIMARY, M_BINS, load_corpus, mixtures,
                    fit_transform_train_only, m_to_bin, matern, cluster_boot)

COLS = ["A", "B", "HGP", "C_FAM", "C_MERF", "C_GPB", "F_A", "F_B", "F_HGP"]


def random_preds(ds, fam, rep, n):
    out = np.full(n, np.nan)
    for rf in range(5):
        p = V5 / "results/cells" / f"{ds}_record_{fam}_r{rep:02d}_f{rf}.npz"
        if p.exists():
            with np.load(p, allow_pickle=False) as z:
                out[z["row"]] = z["prediction"]
    return out


def job(args):
    ds, fam, rep, pars_all = args
    X, y, g = load_corpus(ds)
    mix = mixtures(X, ds)
    n = len(y)
    z = np.load(V7 / "results/matched" / f"{ds}_{fam}_r{rep:02d}.npz", allow_pickle=True)
    row, sfold, rfold = z["row"], z["study_fold"], z["record_fold"]
    gp = np.empty(n); gp[row] = z["group_prediction"]
    c_merf = random_preds(ds, "MERF", rep, n)
    c_gpb = random_preds(ds, "GPBoost", rep, n)
    Zf = {}
    for sf in range(5):
        tr = np.load(V6 / "results/variance" / f"{ds}_{fam}_r{rep:02d}_f{sf}.npz")["train"]
        Zf[sf] = fit_transform_train_only(X[tr], X)[1]
    rtr = {}
    for rf in range(5):
        with np.load(V5 / "results/cells" / f"{ds}_record_{fam}_r{rep:02d}_f{rf}.npz") as zz:
            tr_c = zz["train_indices"]
        for grp in np.unique(g[tr_c]):
            rtr[(rf, str(grp))] = tr_c[g[tr_c] == grp]
    var = "excluded_mates"
    valid = z[f"{var}_valid"]
    Bsq, Bth, mcnt = z[f"{var}_B"], z[f"{var}_theory"], z[f"{var}_m"]
    recs = []
    for i in np.flatnonzero(valid):
        r = int(row[i]); sf = int(sfold[i]); grp = str(z["group"][i])
        mates = rtr[(int(rfold[i]), grp)]
        mates = mates[mix[mates] != mix[r]]
        pars = pars_all[f"{ds}_{fam}_r{rep:02d}_f{sf}"]
        Zm, zt = Zf[sf][mates], Zf[sf][r]
        em = y[mates] - gp[mates]
        K = matern(cdist(Zm, Zm), pars); K[np.diag_indices(len(mates))] += pars["sigma_eps2"]
        kt = matern(np.linalg.norm(Zm - zt, axis=1), pars)
        c, low = cho_factor(K, lower=True, check_finite=False)
        mean_e = float(kt @ cho_solve((c, low), em, check_finite=False))
        prior = pars["tau0_sq"] + pars["tau1_sq"] + pars["sigma_eps2"]
        v = max(prior - float(kt @ cho_solve((c, low), kt, check_finite=False)), 1e-9)
        err = y[r] - gp[r] - mean_e
        recs.append([grp, int(mcnt[i]), float(z["A"][i]), float(Bsq[i]), err * err, float(z["C"][i]),
                     (y[r] - c_merf[r]) ** 2, (y[r] - c_gpb[r]) ** 2, prior, float(Bth[i]), v, rep])
    return ds, fam, rep, recs


def study_equal(rows, cols_idx):
    """v8 order: mean within (study, rep), then over reps, then over studies. Returns (S,p) matrix."""
    acc = {}
    for r in rows:
        v = np.array([r[2 + k] for k in cols_idx], dtype=float)
        a = acc.setdefault((r[0], r[-1]), [np.zeros(len(cols_idx)), 0]); a[0] += v; a[1] += 1
    per = {}
    for (s, _), (sv, c) in acc.items():
        per.setdefault(s, []).append(sv / c)
    return np.array([np.mean(per[s], axis=0) for s in sorted(per)])


def summarize(rows, key):
    ix = {c: k for k, c in enumerate(COLS)}
    base_cols = [ix[c] for c in ["A", "B", "HGP", "C_FAM", "C_MERF", "F_A", "F_B", "F_HGP"]]
    M = study_equal(rows, base_cols)
    names = ["A", "B", "HGP", "C_FAM", "C_MERF", "F_A", "F_B", "F_HGP"]
    mv = M.mean(axis=0)
    out = {n_: float(mv[k]) for k, n_ in enumerate(names)}
    out["studies"] = int(M.shape[0])
    rows_g = [r for r in rows if np.isfinite(r[2 + ix["C_GPB"]])]
    Mg = study_equal(rows_g, [ix["C_GPB"], ix["F_HGP"], ix["F_B"], ix["HGP"]])
    mg = Mg.mean(axis=0)
    out.update(C_GPB_common=float(mg[0]), F_HGP_gpbrows=float(mg[1]), F_B_gpbrows=float(mg[2]),
               HGP_gpbrows=float(mg[3]), gpb_row_share=len(rows_g) / len(rows))
    out["F1_1_ratio_FHGP_over_HGP"] = out["F_HGP"] / out["HGP"]
    out["F1_1_ratio_CI95"] = cluster_boot(M, lambda v: v[7] / v[2], key + "|f11")
    # C*: the better label-aware learner, each forecast compared on that learner's rows
    if out["C_MERF"] <= out["C_GPB_common"]:
        out["C_star_learner"] = "MERF"; cs = out["C_MERF"]; fh = out["F_HGP"]; fb = out["F_B"]
    else:
        out["C_star_learner"] = "GPBoost"; cs = out["C_GPB_common"]; fh = out["F_HGP_gpbrows"]; fb = out["F_B_gpbrows"]
    out["C_star"] = cs
    out["F1_2_rel_err_FHGP"] = fh / cs - 1.0
    out["F1_2_rel_err_FB"] = fb / cs - 1.0
    out["forecast_optimism_FA_minus_FHGP"] = out["F_A"] - out["F_HGP"]
    out["observed_optimism_A_minus_Cstar"] = out["A"] - cs
    out["F_HGP_minus_C_FAM_CI95"] = cluster_boot(M, lambda v: v[7] - v[3], key + "|fc")
    out["F_HGP_minus_C_MERF_CI95"] = cluster_boot(M, lambda v: v[7] - v[4], key + "|fm")
    return out


def main():
    t0 = time.time()
    pars_all = json.loads((V10 / "results/hgp_reml_params.json").read_text(encoding="utf-8"))
    jobs = []
    for fam in ("HGB", "RF"):
        for ds in PRIMARY:
            for rep in range(20):
                sub = {f"{ds}_{fam}_r{rep:02d}_f{f}": pars_all[f"{ds}_{fam}_r{rep:02d}_f{f}"] for f in range(5)}
                jobs.append((ds, fam, rep, sub))
    allrows = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=10) as pool:
        for i, (ds, fam, rep, recs) in enumerate(pool.map(job, jobs), 1):
            allrows.setdefault((ds, fam), []).extend(recs)
            if i % 20 == 0:
                print(f"{i}/{len(jobs)} {time.time()-t0:.0f}s", flush=True)
    res = {}
    for (ds, fam), rows in allrows.items():
        res[f"{ds}|{fam}"] = summarize(rows, f"F1|{ds}|{fam}")
    strata = []
    ix = {c: k for k, c in enumerate(COLS)}
    for (ds, fam), rows in allrows.items():
        for b in M_BINS:
            rb = [r for r in rows if m_to_bin(r[1]) == b]
            if not rb:
                continue
            M = study_equal(rb, [ix["HGP"], ix["F_HGP"], ix["B"], ix["F_B"], ix["C_FAM"]])
            mv = M.mean(axis=0)
            strata.append(dict(dataset=ds, family=fam, m_bin=b, studies=int(M.shape[0]),
                               HGP=float(mv[0]), F_HGP=float(mv[1]), B=float(mv[2]), F_B=float(mv[3]),
                               C_FAM=float(mv[4])))
    hg = [s for s in strata if s["family"] == "HGB"]
    rho = float(spearmanr([s["F_HGP"] for s in hg], [s["HGP"] for s in hg]).statistic)
    hgb = {d: res[f"{d}|HGB"] for d in PRIMARY}
    rf = {d: res[f"{d}|RF"] for d in PRIMARY}
    verdict = {
        "F1_1_pass_each": {d: abs(hgb[d]["F1_1_ratio_FHGP_over_HGP"] - 1) <= 0.20 for d in PRIMARY},
        "F1_2_max_abs_FHGP": max(abs(hgb[d]["F1_2_rel_err_FHGP"]) for d in PRIMARY),
        "F1_2_max_abs_FB": max(abs(hgb[d]["F1_2_rel_err_FB"]) for d in PRIMARY),
        "F1_3_spearman": rho,
        "F1_4_pass_each_RF": {d: abs(rf[d]["F1_1_ratio_FHGP_over_HGP"] - 1) <= 0.20 for d in PRIMARY},
    }
    verdict["F1_2_pass"] = (verdict["F1_2_max_abs_FHGP"] < verdict["F1_2_max_abs_FB"]
                            and verdict["F1_2_max_abs_FHGP"] <= 0.25)
    verdict["F1_3_pass"] = rho >= 0.8
    out = {"prereg": "PREREG_v11_EXT.md F1", "results": res, "strata": strata, "verdict": verdict}
    (OUT / "f1_forecast_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(verdict, indent=1))
    for d in PRIMARY:
        h = hgb[d]
        print(d, {k: round(h[k], 2) for k in ["A", "B", "HGP", "C_FAM", "C_MERF", "C_GPB_common", "F_A", "F_B", "F_HGP"]},
              "C*", h["C_star_learner"])
    print(f"done {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
