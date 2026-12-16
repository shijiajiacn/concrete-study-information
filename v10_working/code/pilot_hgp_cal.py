"""Fast 2-repeat pilot of training-only Hierarchical Additive Residual GP Calibration (HGP-Cal)
on frozen v5/v6 HGB predictions across BCCD, SCM, AACclean, RACclean.
Strictly read-only on v4-v8. Writes nothing to v4-v8.
"""
from pathlib import Path
import csv
import json
import time
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.linalg import cho_factor, cho_solve

V10 = Path(__file__).resolve().parents[1]
BASE = V10.parent
V4 = BASE / "v4_delivery"
V5 = BASE / "v5_delivery"
V6 = BASE / "v6_delivery"
V7 = BASE / "v7_delivery"

PRIMARY = ["BCCD", "SCM", "AACclean", "RACclean"]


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


def fit_hgp_reml(Z_tr, e_tr, g_tr, kernel="matern32"):
    """Exact block-diagonal REML for e_i = mu + u_J + g_J(z_i) + eps_i
    with Cov(e_i, e_j) = sigma2 * [k0 + k1 * K_ell(z_i, z_j) + delta_ij] for same study J.
    Uses profile likelihood over (k0 >= 0, k1 >= 0, ell > 0) with exact closed-form (mu, sigma2).
    """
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
                r = D / ell
                if kernel == "rbf":
                    K = np.exp(-0.5 * (r ** 2))
                else:
                    sr3 = np.sqrt(3.0) * r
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

    # Multi-start profile optimization over theta = [log1p(k0), log1p(k1), log(ell)]
    def loss_fn(theta):
        k0 = float(np.expm1(theta[0]))
        k1 = float(np.expm1(theta[1]))
        ell = float(np.exp(theta[2]))
        return eval_reml(k0, k1, ell)[0]

    bounds = [(0.0, np.log1p(1e4)), (0.0, np.log1p(1e4)), (np.log(0.1 * med_d), np.log(15.0 * med_d))]
    best_obj = 1e18
    best_pars = None

    # Compare pure scalar boundary (k1 = 0) + multiple lengthscale starts
    for init in [
        [np.log1p(1.5), np.log1p(0.5), np.log(0.5 * med_d)],
        [np.log1p(1.5), np.log1p(1.5), np.log(1.5 * med_d)],
        [np.log1p(0.5), np.log1p(2.0), np.log(4.0 * med_d)],
    ]:
        res = minimize(loss_fn, init, method="L-BFGS-B", bounds=bounds, options={"maxiter": 60, "ftol": 1e-7})
        if res.fun < best_obj:
            best_obj = float(res.fun)
            k0, k1, ell = float(np.expm1(res.x[0])), float(np.expm1(res.x[1])), float(np.exp(res.x[2]))
            best_pars = (k0, k1, ell)

    # Also check k1 = 0 boundary explicitly
    res0 = minimize(lambda x: eval_reml(float(np.expm1(x[0])), 0.0, med_d)[0], [np.log1p(1.5)], method="L-BFGS-B", bounds=[(0.0, np.log1p(1e4))])
    if res0.fun <= best_obj:
        best_obj = float(res0.fun)
        best_pars = (float(np.expm1(res0.x[0])), 0.0, med_d)

    k0, k1, ell = best_pars
    obj, mu, sig2 = eval_reml(k0, k1, ell)
    tau0_sq = k0 * sig2
    tau1_sq = k1 * sig2
    tot_study = tau0_sq + tau1_sq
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
        "kernel": kernel,
    }


def hgp_predict(Z_mate, e_mate, Z_tgt, pars):
    """Predict HGP posterior mean residual & variance for target(s) given same-study mates."""
    tau0 = pars["tau0_sq"]
    tau1 = pars["tau1_sq"]
    ell = pars["ell"]
    sig2 = pars["sigma_eps2"]
    kernel = pars["kernel"]
    m = len(e_mate)

    def kern(D):
        if tau1 <= 0.0:
            return np.zeros_like(D)
        r = D / ell
        if kernel == "rbf":
            return tau1 * np.exp(-0.5 * (r ** 2))
        sr3 = np.sqrt(3.0) * r
        return tau1 * (1.0 + sr3) * np.exp(-sr3)

    D_mm = cdist(Z_mate, Z_mate, metric="euclidean")
    K_mm = tau0 + kern(D_mm)
    K_mm[np.diag_indices(m)] += sig2
    c, lower = cho_factor(K_mm, lower=True, check_finite=False)
    alpha = cho_solve((c, lower), e_mate, check_finite=False)

    D_tm = cdist(Z_tgt, Z_mate, metric="euclidean")
    K_tm = tau0 + kern(D_tm)
    mean_e = K_tm @ alpha
    v_mat = cho_solve((c, lower), K_tm.T, check_finite=False)
    var_e = np.maximum((tau0 + tau1 + sig2) - np.sum(K_tm * v_mat.T, axis=1), 1e-9)
    return mean_e, var_e


def main():
    t0 = time.time()
    for ds in PRIMARY:
        X, y, g = load_corpus(ds)
        mix = mixtures(X, ds)
        pars_list = []
        # Test on rep 0 & 1 (10 outer folds)
        study_losses = {}  # grp -> list of (A, B, HGP, N6_or_nan, C, m)
        for rep in range(2):
            m_npz = np.load(V7 / "results/matched" / f"{ds}_HGB_r{rep:02d}.npz", allow_pickle=True)
            m_row = m_npz["row"]
            m_grp = m_npz["group"]
            m_sfold = m_npz["study_fold"]
            m_rfold = m_npz["record_fold"]
            m_A = m_npz["A"]
            m_B = m_npz["excluded_mates_B"]
            m_C = m_npz["C"]
            m_loc = m_npz["excluded_mates_local"]
            m_val = m_npz["excluded_mates_valid"]
            m_gp = m_npz["group_prediction"]

            # Load study-fold training OOF + fit HGP-REML per study_fold
            fold_pars = {}
            fold_Z = {}
            for sf in range(5):
                v6_var = np.load(V6 / "results/variance" / f"{ds}_HGB_r{rep:02d}_f{sf}.npz")
                tr = v6_var["train"]
                oof = v6_var["oof"]
                Z_tr, Z_all = fit_transform_train_only(X[tr], X)
                pars = fit_hgp_reml(Z_tr, y[tr] - oof, g[tr], kernel="matern32")
                fold_pars[sf] = pars
                fold_Z[sf] = Z_all
                pars_list.append(pars)

            # For each random fold, get random training rows from v5 record cache
            rfold_tr = {}
            for rf in range(5):
                with np.load(V5 / "results/cells" / f"{ds}_record_HGB_r{rep:02d}_f{rf}.npz", allow_pickle=False) as zr:
                    rfold_tr[rf] = zr["train_indices"]

            # Map row -> group_prediction for this repeat
            gp_by_row = np.empty(len(y), dtype=float)
            gp_by_row[m_row] = m_gp

            # Evaluate HGP-Cal on every valid excluded_mates test row
            for idx_i in np.flatnonzero(m_val):
                r_i = int(m_row[idx_i])
                sf = int(m_sfold[idx_i])
                rf = int(m_rfold[idx_i])
                grp = str(m_grp[idx_i])
                tr_c = rfold_tr[rf]
                mates = tr_c[(g[tr_c] == grp) & (mix[tr_c] != mix[r_i])]
                assert len(mates) >= 1
                Z_all = fold_Z[sf]
                e_mates = y[mates] - gp_by_row[mates]
                mean_e, var_e = hgp_predict(Z_all[mates], e_mates, Z_all[r_i:r_i+1], fold_pars[sf])
                pred_hgp = gp_by_row[r_i] + float(mean_e[0])
                err_hgp = (y[r_i] - pred_hgp) ** 2
                err_A = float(m_A[idx_i])
                err_B = float(m_B[idx_i])
                err_C = float(m_C[idx_i])
                err_loc = float(m_loc[idx_i]) if np.isfinite(m_loc[idx_i]) else np.nan
                study_losses.setdefault(grp, []).append((err_A, err_B, err_hgp, err_loc, err_C, float(var_e[0])))

        # Study-equal and record-weighted summaries
        s_arr = np.array([np.mean(v, axis=0) for v in study_losses.values()])
        r_arr = np.vstack([np.array(v) for v in study_losses.values()])
        LA, LB, LH, LL, LC = s_arr[:, 0].mean(), s_arr[:, 1].mean(), s_arr[:, 2].mean(), np.nanmean(s_arr[:, 3]), s_arr[:, 4].mean()
        rLA, rLB, rLH, rLC = r_arr[:, 0].mean(), r_arr[:, 1].mean(), r_arr[:, 2].mean(), r_arr[:, 4].mean()

        med_tau0 = np.median([p["tau0_sq"] for p in pars_list])
        med_tau1 = np.median([p["tau1_sq"] for p in pars_list])
        med_sig = np.median([p["sigma_eps2"] for p in pars_list])
        med_phi_off = np.median([p["phi_offset"] for p in pars_list])
        med_phi_loc = np.median([p["phi_local"] for p in pars_list])
        med_d_reml = np.median([p["delta_reml"] for p in pars_list])
        med_ell = np.median([p["ell"] for p in pars_list])

        print(
            f"\n=== {ds} (2-rep pilot, {len(study_losses)} studies) ===\n"
            f"  REML: tau0^2={med_tau0:.1f}, tau1^2={med_tau1:.1f}, sig_eps^2={med_sig:.1f}, "
            f"ell={med_ell:.2f}, Phi_offset={med_phi_off*100:.1f}%, Phi_local={med_phi_loc*100:.1f}%, "
            f"median dREML={med_d_reml:.1f}\n"
            f"  Study-equal  : A={LA:.2f}, B={LB:.2f}, HGP={LH:.2f}, N6={LL:.2f}, C={LC:.2f} | "
            f"rho_B={100*(LA-LB)/(LA-LC):.1f}%, rho_HGP={100*(LA-LH)/(LA-LC):.1f}% (HGP-B={LH-LB:+.2f})\n"
            f"  Record-weight: A={rLA:.2f}, B={rLB:.2f}, HGP={rLH:.2f}, C={rLC:.2f} | "
            f"rho_B={100*(rLA-rLB)/(rLA-rLC):.1f}%, rho_HGP={100*(rLA-rLH)/(rLA-rLC):.1f}% (HGP-B={rLH-rLB:+.2f})",
            flush=True,
        )
    print(f"\nElapsed: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
