"""Full 20-repeat x 5-fold x 4-corpus x 2-family (HGB, RF) HGP-Cal matched-record benchmark.
Strictly read-only on v4_delivery..v8_delivery. Writes only to v10_working/results/.
Uses exact block-diagonal training-only REML for:
  Cov(e_i, e_j) = tau0^2 + tau1^2 * K_Matern32(z_i, z_j; ell) + sigma_eps^2 * delta_ij
within each study, 0 across studies.
"""
from pathlib import Path
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import csv
import json
import time
import hashlib
import datetime
import concurrent.futures
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import spearmanr

V10 = Path(__file__).resolve().parents[1]
BASE = V10.parent
V4 = BASE / "v4_delivery"
V5 = BASE / "v5_delivery"
V6 = BASE / "v6_delivery"
V7 = BASE / "v7_delivery"
OUT = V10 / "results"
OUT.mkdir(parents=True, exist_ok=True)

PRIMARY = ["BCCD", "SCM", "AACclean", "RACclean"]
FAMILIES = ["HGB", "RF"]
VARIANTS = ["all_mates", "excluded_mates", "strict_common_cohort"]
M_BINS = ["1", "2", "3", "4-5", "6-10", ">10"]


def read_csv_rows(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def to_float(v):
    if v is None or v == "" or v.lower() in ("nan", "na", "none"):
        return np.nan
    return float(v)


def load_corpus(name):
    if name == "BCCD":
        rows = [
            r for r in read_csv_rows(V4 / "inputs/v3/source_package/reproducibility/data/D28.csv")
            if r["dataset"] == "BCCD"
        ]
        cols = [
            "cement", "slag", "fly_ash", "silica_fume", "limestone_powder",
            "calcined_clay", "water", "superplasticizer", "coarse_aggregate",
            "fine_aggregate", "age_days", "curing_temp_C", "curing_RH_pct",
            "specimen_volume", "aspect_ratio", "is_cylindrical", "wb",
            "binder_total", "scm_ratio", "sp_ratio", "sand_ratio",
            "paste_volume", "agg_total", "log_age",
        ]
    elif name == "AACclean":
        all_rows = read_csv_rows(V4 / "data/AAC_fixed.csv")
        idx = json.loads((V5 / "data/AACclean_rows.json").read_text(encoding="utf-8"))
        rows = [all_rows[i] for i in idx]
        cols = [c for c in all_rows[0].keys() if c not in ("source_study_id", "strength_cube_eq", "original_row")]
    elif name == "RACclean":
        all_rows = read_csv_rows(V4 / "data/RAC.csv")
        idx = json.loads((V5 / "data/RACclean_rows.json").read_text(encoding="utf-8"))
        rows = [all_rows[i] for i in idx]
        cols = [c for c in all_rows[0].keys() if c not in ("source_study_id", "strength_cube_eq", "original_row")]
    elif name == "SCM":
        meta = json.loads((V5 / "data/SCM_schema.json").read_text(encoding="utf-8"))
        rows = read_csv_rows(V5 / "data/SCM.csv")
        cols = meta["features"]
    else:
        raise ValueError(name)
    X = np.array([[to_float(r[c]) for c in cols] for r in rows], dtype=float)
    y = np.array([to_float(r["strength_cube_eq"]) for r in rows], dtype=float)
    g = np.array([str(r["source_study_id"]) for r in rows], dtype=object)
    return X, y, g


def mixtures(X, name):
    ix = (
        list(range(10)) if name == "BCCD"
        else list(range(13)) if name.startswith("AAC")
        else [3, 4, 5, 6, 7, 8, 10] if name.startswith("RAC")
        else list(range(8))
    )
    return np.array([
        "|".join("NA" if np.isnan(v) else str(0.0 if v == 0 else v) for v in row)
        for row in X[:, ix]
    ], dtype=object)


def fit_transform_train_only(X_tr, X_te):
    med = np.nanmedian(X_tr, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    A = np.where(np.isnan(X_tr), med, X_tr)
    Z = np.where(np.isnan(X_te), med, X_te)
    mu = A.mean(axis=0)
    sd = A.std(axis=0)
    sd = np.where(sd == 0.0, 1.0, sd)
    return (A - mu) / sd, (Z - mu) / sd


def m_to_bin(m):
    if m == 1:
        return "1"
    if m == 2:
        return "2"
    if m == 3:
        return "3"
    if m <= 5:
        return "4-5"
    if m <= 10:
        return "6-10"
    return ">10"


def fit_hgp_reml(Z_tr, e_tr, g_tr):
    """Exact block-diagonal REML for Matérn-3/2 hierarchical additive residual GP + exact training LOO studentized quantile."""
    N = len(e_tr)
    p_dim = Z_tr.shape[1]
    blocks = []
    pos_dists = []
    for grp in np.unique(g_tr):
        ix = np.flatnonzero(g_tr == grp)
        D = cdist(Z_tr[ix], Z_tr[ix], metric="euclidean")
        blocks.append((D, e_tr[ix], len(ix)))
        if len(ix) > 1:
            tri = D[np.triu_indices(len(ix), k=1)]
            tri = tri[tri > 1e-9]
            if len(tri):
                pos_dists.append(tri)
    med_d = float(np.median(np.concatenate(pos_dists))) if pos_dists else float(np.sqrt(p_dim))
    med_d = max(med_d, 0.25)

    def eval_reml(k0, k1, ell):
        logdet = 0.0
        sum_1_inv_1 = 0.0
        sum_1_inv_e = 0.0
        sum_e_inv_e = 0.0
        for D, ev, ns in blocks:
            if k1 > 0.0:
                sr3 = (np.sqrt(3.0) / ell) * D
                K = (1.0 + sr3) * np.exp(-sr3)
                S = k0 + k1 * K
            else:
                S = np.full((ns, ns), k0, dtype=float)
            S[np.diag_indices(ns)] += 1.0
            try:
                c, lower = cho_factor(S, lower=True, check_finite=False)
            except np.linalg.LinAlgError:
                return 1e18, 0.0, 1e6
            logdet += 2.0 * float(np.sum(np.log(np.diag(c))))
            ones = np.ones(ns, dtype=float)
            inv_1 = cho_solve((c, lower), ones, check_finite=False)
            inv_e = cho_solve((c, lower), ev, check_finite=False)
            sum_1_inv_1 += float(ones @ inv_1)
            sum_1_inv_e += float(ones @ inv_e)
            sum_e_inv_e += float(ev @ inv_e)
        mu = sum_1_inv_e / sum_1_inv_1
        quad = max(sum_e_inv_e - mu * sum_1_inv_e, 1e-12)
        sig2 = max(quad / (N - 1), 1e-12)
        obj = (N - 1) * np.log(sig2) + logdet + np.log(sum_1_inv_1)
        return float(obj), float(mu), float(sig2)

    def loss_fn(theta):
        return eval_reml(float(np.expm1(theta[0])), float(np.expm1(theta[1])), float(np.exp(theta[2])))[0]

    bounds = [(0.0, np.log1p(1e4)), (0.0, np.log1p(1e4)), (np.log(0.1 * med_d), np.log(15.0 * med_d))]
    best_obj = 1e18
    best_pars = None
    for init in (
        [np.log1p(1.5), np.log1p(0.8), np.log(0.6 * med_d)],
        [np.log1p(1.5), np.log1p(1.5), np.log(1.8 * med_d)],
        [np.log1p(0.5), np.log1p(2.0), np.log(4.5 * med_d)],
    ):
        res = minimize(loss_fn, init, method="L-BFGS-B", bounds=bounds, options={"maxiter": 60, "ftol": 1e-7})
        if res.fun < best_obj:
            best_obj = float(res.fun)
            best_pars = (float(np.expm1(res.x[0])), float(np.expm1(res.x[1])), float(np.exp(res.x[2])))

    res0 = minimize(
        lambda x: eval_reml(float(np.expm1(x[0])), 0.0, med_d)[0],
        [np.log1p(1.5)],
        method="L-BFGS-B",
        bounds=[(0.0, np.log1p(1e4))],
    )
    if res0.fun <= best_obj:
        best_obj = float(res0.fun)
        best_pars = (float(np.expm1(res0.x[0])), 0.0, med_d)

    k0, k1, ell = best_pars
    obj, mu, sig2 = eval_reml(k0, k1, ell)
    tau0_sq = k0 * sig2
    tau1_sq = k1 * sig2
    tot_study = tau0_sq + tau1_sq

    # Compute training-only within-study LOO studentized residual 95% quantile for HGP & scalar BLUP
    # (Rasmussen & Williams Eq. 5.12: e_loo_i = (S^{-1} e)_i / (S^{-1})_ii, v_loo_i = sig2 / (S^{-1})_ii)
    k0_sc = float(np.expm1(res0.x[0]))
    _, _, sig2_sc = eval_reml(k0_sc, 0.0, med_d)

    def loo_q95(kk0, kk1, ll, s2):
        scores = []
        for D, ev, ns in blocks:
            if ns < 2:
                continue
            if kk1 > 0.0:
                sr3 = (np.sqrt(3.0) / ll) * D
                S = kk0 + kk1 * (1.0 + sr3) * np.exp(-sr3)
            else:
                S = np.full((ns, ns), kk0, dtype=float)
            S[np.diag_indices(ns)] += 1.0
            c, lower = cho_factor(S, lower=True, check_finite=False)
            S_inv = cho_solve((c, lower), np.eye(ns), check_finite=False)
            alpha = S_inv @ ev
            diag_inv = np.maximum(np.diag(S_inv), 1e-12)
            e_loo = alpha / diag_inv
            v_loo = np.maximum(s2 / diag_inv, 1e-12)
            scores.append(np.abs(e_loo) / np.sqrt(v_loo))
        if not scores:
            return 1.959963984540054
        all_s = np.concatenate(scores)
        n_s = len(all_s)
        lvl = min(np.ceil(0.95 * (n_s + 1)) / n_s, 1.0)
        return float(np.quantile(all_s, lvl, method="higher"))

    q95_hgp = loo_q95(k0, k1, ell, sig2)
    q95_blup = loo_q95(k0_sc, 0.0, med_d, sig2_sc)

    return {
        "mu": mu,
        "sigma_eps2": sig2,
        "tau0_sq": tau0_sq,
        "tau1_sq": tau1_sq,
        "ell": ell,
        "med_d": med_d,
        "icc_total": tot_study / (tot_study + sig2) if (tot_study + sig2) > 0 else 0.0,
        "phi_offset": tau0_sq / tot_study if tot_study > 0 else 1.0,
        "phi_local": tau1_sq / tot_study if tot_study > 0 else 0.0,
        "reml_obj": obj,
        "reml_obj_scalar": float(res0.fun),
        "delta_reml": float(res0.fun - obj),
        "q95_loo_hgp": q95_hgp,
        "q95_loo_blup": q95_blup,
        "scalar_sigma2": sig2_sc,
        "scalar_tau2": k0_sc * sig2_sc,
    }


def hgp_predict_single(Z_mate, e_mate, z_tgt, pars):
    tau0 = pars["tau0_sq"]
    tau1 = pars["tau1_sq"]
    ell = pars["ell"]
    sig2 = pars["sigma_eps2"]
    m = len(e_mate)

    D_mm = cdist(Z_mate, Z_mate, metric="euclidean")
    if tau1 > 0.0:
        sr3 = (np.sqrt(3.0) / ell) * D_mm
        K_mm = tau0 + tau1 * (1.0 + sr3) * np.exp(-sr3)
    else:
        K_mm = np.full((m, m), tau0, dtype=float)
    K_mm[np.diag_indices(m)] += sig2
    c, lower = cho_factor(K_mm, lower=True, check_finite=False)
    alpha = cho_solve((c, lower), e_mate, check_finite=False)

    d_tm = np.linalg.norm(Z_mate - z_tgt, axis=1)
    if tau1 > 0.0:
        sr3_t = (np.sqrt(3.0) / ell) * d_tm
        k_t = tau0 + tau1 * (1.0 + sr3_t) * np.exp(-sr3_t)
    else:
        k_t = np.full(m, tau0, dtype=float)
    mean_e = float(k_t @ alpha)
    v_sol = cho_solve((c, lower), k_t, check_finite=False)
    var_e = max(float((tau0 + tau1 + sig2) - (k_t @ v_sol)), 1e-9)
    return mean_e, var_e


def process_repeat_job(job):
    """Worker: runs 1 (dataset, family, rep) — fits 5 study-fold HGP-REML models and evaluates all 3 variants."""
    ds, fam, rep = job
    X, y, g = load_corpus(ds)
    mix = mixtures(X, ds)

    m_npz = np.load(V7 / "results/matched" / f"{ds}_{fam}_r{rep:02d}.npz", allow_pickle=True)
    m_row = m_npz["row"]
    m_grp = m_npz["group"]
    m_sfold = m_npz["study_fold"]
    m_rfold = m_npz["record_fold"]
    m_A = m_npz["A"]
    m_C = m_npz["C"]
    m_gp = m_npz["group_prediction"]

    gp_by_row = np.empty(len(y), dtype=float)
    gp_by_row[m_row] = m_gp

    # Fit 5 outer-training HGP-REML models strictly on outer training OOF residuals
    fold_pars = {}
    fold_Z = {}
    for sf in range(5):
        v6_var = np.load(V6 / "results/variance" / f"{ds}_{fam}_r{rep:02d}_f{sf}.npz")
        tr = v6_var["train"]
        oof = v6_var["oof"]
        Z_tr, Z_all = fit_transform_train_only(X[tr], X)
        fold_pars[sf] = fit_hgp_reml(Z_tr, y[tr] - oof, g[tr])
        fold_Z[sf] = Z_all

    # Random fold training indices
    rfold_tr = {}
    for rf in range(5):
        with np.load(V5 / "results/cells" / f"{ds}_record_{fam}_r{rep:02d}_f{rf}.npz", allow_pickle=False) as zr:
            rfold_tr[rf] = zr["train_indices"]

    # Pre-index by (rf, grp) for speed
    rf_grp_rows = {}
    for rf in range(5):
        tr_c = rfold_tr[rf]
        for grp in np.unique(g[tr_c]):
            rf_grp_rows[(rf, str(grp))] = tr_c[g[tr_c] == grp]

    # Evaluate HGP on all_mates and excluded_mates (strict_common_cohort uses excluded_mates on valid subset)
    n_rows = len(m_row)
    hgp_sq = {}
    hgp_var = {}
    hgp_abs = {}
    hgp_nll = {}
    hgp_cov95_ana = {}
    hgp_cov95_con = {}
    hgp_w95_ana = {}
    hgp_w95_con = {}
    blup_nll = {}
    blup_cov95_ana = {}
    blup_cov95_con = {}
    blup_w95_ana = {}
    blup_w95_con = {}

    for base_mode in ("all_mates", "excluded_mates"):
        val_mask = m_npz[f"{base_mode}_valid"]
        B_sq = m_npz[f"{base_mode}_B"]
        B_th = m_npz[f"{base_mode}_theory"]
        arr_sq = np.full(n_rows, np.nan)
        arr_var = np.full(n_rows, np.nan)
        arr_abs = np.full(n_rows, np.nan)
        arr_hnll = np.full(n_rows, np.nan)
        arr_hc_a = np.full(n_rows, np.nan)
        arr_hc_c = np.full(n_rows, np.nan)
        arr_hw_a = np.full(n_rows, np.nan)
        arr_hw_c = np.full(n_rows, np.nan)
        arr_bnll = np.full(n_rows, np.nan)
        arr_bc_a = np.full(n_rows, np.nan)
        arr_bc_c = np.full(n_rows, np.nan)
        arr_bw_a = np.full(n_rows, np.nan)
        arr_bw_c = np.full(n_rows, np.nan)

        for idx_i in np.flatnonzero(val_mask):
            r_i = int(m_row[idx_i])
            sf = int(m_sfold[idx_i])
            rf = int(m_rfold[idx_i])
            grp = str(m_grp[idx_i])
            mates = rf_grp_rows[(rf, grp)]
            if base_mode == "excluded_mates":
                mates = mates[mix[mates] != mix[r_i]]
            assert len(mates) >= 1
            pars = fold_pars[sf]
            Z_all = fold_Z[sf]
            mean_e, var_e = hgp_predict_single(Z_all[mates], y[mates] - gp_by_row[mates], Z_all[r_i], pars)
            err = y[r_i] - (gp_by_row[r_i] + mean_e)
            sq = err * err
            sd_h = np.sqrt(var_e)
            arr_sq[idx_i] = sq
            arr_var[idx_i] = var_e
            arr_abs[idx_i] = abs(err)
            arr_hnll[idx_i] = 0.5 * (np.log(2.0 * np.pi * var_e) + sq / var_e)
            arr_hc_a[idx_i] = 1.0 if abs(err) <= 1.959963984540054 * sd_h else 0.0
            arr_hc_c[idx_i] = 1.0 if abs(err) <= pars["q95_loo_hgp"] * sd_h else 0.0
            arr_hw_a[idx_i] = 2.0 * 1.959963984540054 * sd_h
            arr_hw_c[idx_i] = 2.0 * pars["q95_loo_hgp"] * sd_h

            # Scalar BLUP uncertainty comparator using saved theory variance B_th[idx_i]
            vb = max(float(B_th[idx_i]), 1e-9)
            sdb = np.sqrt(vb)
            bsq = float(B_sq[idx_i])
            babs = np.sqrt(max(bsq, 0.0))
            arr_bnll[idx_i] = 0.5 * (np.log(2.0 * np.pi * vb) + bsq / vb)
            arr_bc_a[idx_i] = 1.0 if babs <= 1.959963984540054 * sdb else 0.0
            arr_bc_c[idx_i] = 1.0 if babs <= pars["q95_loo_blup"] * sdb else 0.0
            arr_bw_a[idx_i] = 2.0 * 1.959963984540054 * sdb
            arr_bw_c[idx_i] = 2.0 * pars["q95_loo_blup"] * sdb

        hgp_sq[base_mode] = arr_sq
        hgp_var[base_mode] = arr_var
        hgp_abs[base_mode] = arr_abs
        hgp_nll[base_mode] = arr_hnll
        hgp_cov95_ana[base_mode] = arr_hc_a
        hgp_cov95_con[base_mode] = arr_hc_c
        hgp_w95_ana[base_mode] = arr_hw_a
        hgp_w95_con[base_mode] = arr_hw_c
        blup_nll[base_mode] = arr_bnll
        blup_cov95_ana[base_mode] = arr_bc_a
        blup_cov95_con[base_mode] = arr_bc_c
        blup_w95_ana[base_mode] = arr_bw_a
        blup_w95_con[base_mode] = arr_bw_c

    # Aggregate per-study & per-m-bin summaries for this repeat
    rep_out = {"dataset": ds, "family": fam, "rep": rep, "fold_pars": fold_pars, "variants": {}}
    for var in VARIANTS:
        src_mode = "all_mates" if var == "all_mates" else "excluded_mates"
        valid = m_npz[f"{var}_valid"]
        B_arr = m_npz[f"{var}_B"]
        m_cnt = m_npz[f"{var}_m"]
        H_arr = hgp_sq[src_mode]

        # Per-study summary (for study-equal and record-weighted aggregation)
        per_study = {}
        per_bin_study = {b: {} for b in M_BINS}
        # Also record row-level pairs of (sd_hgp, abs_err_hgp) for Spearman UQ discrimination on excluded_mates
        uq_pairs = None
        if var == "excluded_mates":
            iv = np.flatnonzero(valid)
            rho_sp = float(spearmanr(np.sqrt(hgp_var[src_mode][iv]), hgp_abs[src_mode][iv]).statistic)
            uq_pairs = rho_sp

        for grp in np.unique(m_grp[valid]):
            grp_s = str(grp)
            mask = valid & (m_grp == grp)
            cnt = int(mask.sum())
            per_study[grp_s] = {
                "n": cnt,
                "A": float(m_A[mask].mean()),
                "B": float(B_arr[mask].mean()),
                "H": float(H_arr[mask].mean()),
                "C": float(m_C[mask].mean()),
                "hnll": float(hgp_nll[src_mode][mask].mean()),
                "bnll": float(blup_nll[src_mode][mask].mean()),
                "hc_a": float(hgp_cov95_ana[src_mode][mask].mean()),
                "hc_c": float(hgp_cov95_con[src_mode][mask].mean()),
                "hw_a": float(hgp_w95_ana[src_mode][mask].mean()),
                "hw_c": float(hgp_w95_con[src_mode][mask].mean()),
                "bc_a": float(blup_cov95_ana[src_mode][mask].mean()),
                "bc_c": float(blup_cov95_con[src_mode][mask].mean()),
                "bw_a": float(blup_w95_ana[src_mode][mask].mean()),
                "bw_c": float(blup_w95_con[src_mode][mask].mean()),
            }
            if var == "excluded_mates":
                for idx_r in np.flatnonzero(mask):
                    b = m_to_bin(int(m_cnt[idx_r]))
                    per_bin_study[b].setdefault(grp_s, []).append((
                        float(m_A[idx_r]), float(B_arr[idx_r]), float(H_arr[idx_r]), float(m_C[idx_r])
                    ))

        bin_summary = {}
        if var == "excluded_mates":
            for b in M_BINS:
                bin_summary[b] = {
                    gs: [float(x) for x in np.mean(vals, axis=0)]
                    for gs, vals in per_bin_study[b].items()
                }
        rep_out["variants"][var] = {
            "per_study": per_study,
            "bin_study": bin_summary,
            "uq_spearman": uq_pairs,
        }
    return rep_out


def boot_rng(key):
    return np.random.default_rng(int(hashlib.sha256(("20261212_v10|" + key).encode()).hexdigest()[:16], 16))


def aggregate_all(rep_results):
    """Aggregate across 20 repeats with 2,000 whole-study cluster bootstraps (matching v7 protocol)."""
    by_df = {}
    all_reml_params = {}
    for rr in rep_results:
        ds, fam, rep = rr["dataset"], rr["family"], rr["rep"]
        by_df.setdefault((ds, fam), []).append(rr)
        for sf, p in rr["fold_pars"].items():
            all_reml_params[f"{ds}_{fam}_r{rep:02d}_f{sf}"] = p

    reml_summary = {}
    matched_summary = []
    m_strata_rows = []

    for ds in PRIMARY:
        for fam in FAMILIES:
            reps = sorted(by_df[(ds, fam)], key=lambda x: x["rep"])
            # 1. REML parameter medians & ranges over 100 outer folds
            fp_list = [p for rr in reps for p in rr["fold_pars"].values()]
            rsum = {"dataset": ds, "family": fam, "outer_folds": len(fp_list)}
            for k in ["tau0_sq", "tau1_sq", "sigma_eps2", "ell", "icc_total", "phi_offset", "phi_local", "delta_reml", "q95_loo_hgp", "q95_loo_blup"]:
                vals = np.array([p[k] for p in fp_list], dtype=float)
                rsum[f"{k}_median"] = float(np.median(vals))
                rsum[f"{k}_min"] = float(np.min(vals))
                rsum[f"{k}_max"] = float(np.max(vals))
            reml_summary[f"{ds}_{fam}"] = rsum

            # 2. Matched summary across all 3 variants
            for var in VARIANTS:
                # Collect per-study repeat averages
                study_reps = {}
                for rr in reps:
                    for gs, d in rr["variants"][var]["per_study"].items():
                        study_reps.setdefault(gs, []).append(d)

                studies = sorted(study_reps.keys())
                S = len(studies)
                fields = ["A", "B", "H", "C", "hnll", "bnll", "hc_a", "hc_c", "hw_a", "hw_c", "bc_a", "bc_c", "bw_a", "bw_c"]
                # Study-equal: average over available repeats within study
                se_mat = {f: np.array([np.mean([r[f] for r in study_reps[s]]) for s in studies]) for f in fields}
                # Record-weighted: total sum over all row-repeats in study, weight = total row-repeats
                rw_w = np.array([sum(r["n"] for r in study_reps[s]) for s in studies], dtype=float)
                rw_mat = {
                    f: np.array([sum(r["n"] * r[f] for r in study_reps[s]) / sum(r["n"] for r in study_reps[s]) for s in studies])
                    for f in fields
                }

                def compute_stats(mat, w, boot_key):
                    w_norm = w / w.sum()
                    LA = float(w_norm @ mat["A"])
                    LB = float(w_norm @ mat["B"])
                    LH = float(w_norm @ mat["H"])
                    LC = float(w_norm @ mat["C"])
                    denom = LA - LC
                    rho_B = (LA - LB) / denom
                    rho_H = (LA - LH) / denom
                    D_H_C = LH - LC
                    D_H_B = LH - LB

                    rng = boot_rng(boot_key)
                    idx = rng.integers(0, S, size=(2000, S))
                    wb = w[idx]
                    wb = wb / wb.sum(axis=1, keepdims=True)
                    bA = (wb * mat["A"][idx]).sum(axis=1)
                    bB = (wb * mat["B"][idx]).sum(axis=1)
                    bH = (wb * mat["H"][idx]).sum(axis=1)
                    bC = (wb * mat["C"][idx]).sum(axis=1)
                    bden = bA - bC
                    ok = bden > 0
                    b_rho_H = (bA[ok] - bH[ok]) / bden[ok]
                    b_D_H_C = bH - bC
                    b_D_H_B = bH - bB

                    out = {
                        "A": LA, "B": LB, "HGP": LH, "C": LC,
                        "rho_B": float(rho_B),
                        "rho_HGP": float(rho_H),
                        "rho_HGP_CI95": [float(np.percentile(b_rho_H, 2.5)), float(np.percentile(b_rho_H, 97.5))],
                        "D_HGP_minus_C": float(D_H_C),
                        "D_HGP_minus_C_CI95": [float(np.percentile(b_D_H_C, 2.5)), float(np.percentile(b_D_H_C, 97.5))],
                        "D_HGP_minus_B": float(D_H_B),
                        "D_HGP_minus_B_CI95": [float(np.percentile(b_D_H_B, 2.5)), float(np.percentile(b_D_H_B, 97.5))],
                        "nonpositive_denom_boots": int((~ok).sum()),
                        "HGP_NLL": float(w_norm @ mat["hnll"]),
                        "BLUP_NLL": float(w_norm @ mat["bnll"]),
                        "HGP_cov95_ana": float(w_norm @ mat["hc_a"]),
                        "HGP_width95_ana": float(w_norm @ mat["hw_a"]),
                        "HGP_cov95_con": float(w_norm @ mat["hc_c"]),
                        "HGP_width95_con": float(w_norm @ mat["hw_c"]),
                        "BLUP_cov95_ana": float(w_norm @ mat["bc_a"]),
                        "BLUP_width95_ana": float(w_norm @ mat["bw_a"]),
                        "BLUP_cov95_con": float(w_norm @ mat["bc_c"]),
                        "BLUP_width95_con": float(w_norm @ mat["bw_c"]),
                    }
                    return out

                se_stats = compute_stats(se_mat, np.ones(S), f"se|{ds}|{fam}|{var}")
                rw_stats = compute_stats(rw_mat, rw_w, f"rw|{ds}|{fam}|{var}")
                sp_list = [rr["variants"][var]["uq_spearman"] for rr in reps if rr["variants"][var]["uq_spearman"] is not None]
                rec = {
                    "dataset": ds, "family": fam, "variant": var, "studies": S,
                    "row_repeats": int(rw_w.sum()),
                    "uq_spearman_mean": float(np.mean(sp_list)) if sp_list else None,
                    "uq_spearman_sd": float(np.std(sp_list, ddof=1)) if len(sp_list) > 1 else None,
                    "study_equal": se_stats,
                    "record_weighted": rw_stats,
                }
                matched_summary.append(rec)

                # 3. m-strata summary for excluded_mates
                if var == "excluded_mates":
                    for b in M_BINS:
                        st_b = {}
                        for rr in reps:
                            for gs, vals in rr["variants"][var]["bin_study"][b].items():
                                st_b.setdefault(gs, []).append(vals)
                        if not st_b:
                            continue
                        arr = np.array([np.mean(v, axis=0) for v in st_b.values()])
                        m_strata_rows.append({
                            "dataset": ds, "family": fam, "variant": var, "bin": b,
                            "studies": len(st_b),
                            "A": float(arr[:, 0].mean()),
                            "B": float(arr[:, 1].mean()),
                            "HGP": float(arr[:, 2].mean()),
                            "C": float(arr[:, 3].mean()),
                        })

    return all_reml_params, reml_summary, matched_summary, m_strata_rows


def main():
    t0 = time.time()
    jobs = [(ds, fam, rep) for ds in PRIMARY for fam in FAMILIES for rep in range(20)]
    print(f"Launching {len(jobs)} repeat-jobs across 8 CPU workers...", flush=True)
    rep_results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as pool:
        for i, rr in enumerate(pool.map(process_repeat_job, jobs), 1):
            rep_results.append(rr)
            if i % 20 == 0 or i == len(jobs):
                print(f"  completed {i}/{len(jobs)} jobs ({time.time()-t0:.1f}s)", flush=True)

    all_reml_params, reml_summary, matched_summary, m_strata_rows = aggregate_all(rep_results)

    (OUT / "hgp_reml_params.json").write_text(json.dumps(all_reml_params, indent=2), encoding="utf-8")
    (OUT / "hgp_reml_summary.json").write_text(json.dumps(reml_summary, indent=2), encoding="utf-8")
    (OUT / "hgp_matched_summary.json").write_text(
        json.dumps({"utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "results": matched_summary}, indent=2),
        encoding="utf-8",
    )
    with open(OUT / "hgp_m_strata.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "family", "variant", "bin", "studies", "A", "B", "HGP", "C"])
        w.writeheader()
        w.writerows(m_strata_rows)

    print("\n================ FULL 20-REPEAT HGP-CAL SUMMARY (excluded_mates) ================", flush=True)
    for rec in matched_summary:
        if rec["variant"] != "excluded_mates":
            continue
        se = rec["study_equal"]
        rw = rec["record_weighted"]
        rs = reml_summary[f"{rec['dataset']}_{rec['family']}"]
        print(
            f"\n[{rec['dataset']} | {rec['family']}] (S={rec['studies']}, med dREML={rs['delta_reml_median']:.1f}, "
            f"tau0^2={rs['tau0_sq_median']:.1f}, tau1^2={rs['tau1_sq_median']:.1f}, sig_eps^2={rs['sigma_eps2_median']:.1f}, "
            f"Phi_off={rs['phi_offset_median']*100:.1f}%, ell={rs['ell_median']:.2f})\n"
            f"  SE: A={se['A']:.2f}, B={se['B']:.2f}, HGP={se['HGP']:.2f}, C={se['C']:.2f} | "
            f"rho_B={se['rho_B']*100:.1f}%, rho_HGP={se['rho_HGP']*100:.1f}% [{se['rho_HGP_CI95'][0]*100:.1f}, {se['rho_HGP_CI95'][1]*100:.1f}] | "
            f"HGP-B={se['D_HGP_minus_B']:+.2f} [{se['D_HGP_minus_B_CI95'][0]:+.1f}, {se['D_HGP_minus_B_CI95'][1]:+.1f}] | "
            f"HGP-C={se['D_HGP_minus_C']:+.2f} [{se['D_HGP_minus_C_CI95'][0]:+.1f}, {se['D_HGP_minus_C_CI95'][1]:+.1f}]\n"
            f"  RW: A={rw['A']:.2f}, B={rw['B']:.2f}, HGP={rw['HGP']:.2f}, C={rw['C']:.2f} | "
            f"rho_B={rw['rho_B']*100:.1f}%, rho_HGP={rw['rho_HGP']*100:.1f}% [{rw['rho_HGP_CI95'][0]*100:.1f}, {rw['rho_HGP_CI95'][1]*100:.1f}] | "
            f"HGP-C={rw['D_HGP_minus_C']:+.2f} [{rw['D_HGP_minus_C_CI95'][0]:+.1f}, {rw['D_HGP_minus_C_CI95'][1]:+.1f}]\n"
            f"  UQ (SE): NLL HGP={se['HGP_NLL']:.3f} vs BLUP={se['BLUP_NLL']:.3f} | "
            f"Con95 HGP cov={se['HGP_cov95_con']:.3f} w={se['HGP_width95_con']:.1f} vs BLUP cov={se['BLUP_cov95_con']:.3f} w={se['BLUP_width95_con']:.1f} | "
            f"Spearman(sd,|e|)={rec['uq_spearman_mean']:.3f}",
            flush=True,
        )
    print(f"\nTotal runtime: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
