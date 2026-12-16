"""Monte-Carlo & known-truth verification of v10 Theory (Proposition 1, HGP-Cal exact risk,
scalar BLUP degenerate limit, and known-truth HGP-REML parameter recovery).
"""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from scipy.linalg import cho_factor, cho_solve

# Import fit_hgp_reml and hgp_predict from pilot_hgp_cal
from pilot_hgp_cal import fit_hgp_reml, hgp_predict

V10 = Path(__file__).resolve().parents[1]
OUT = V10 / "results"
OUT.mkdir(parents=True, exist_ok=True)


def kern_m32(D, tau1_sq, ell):
    r = np.sqrt(3.0) * D / ell
    return tau1_sq * (1.0 + r) * np.exp(-r)


def main():
    rng = np.random.default_rng(20261212)

    # 1. Verify exact degenerate limit: tau1_sq = 0 => HGP-Cal == classical scalar BLUP to 1e-12
    tau0_sq, sig2 = 120.0, 60.0
    Z_m = rng.normal(0.0, 1.0, size=(7, 5))
    Z_t = rng.normal(0.0, 1.0, size=(4, 5))
    e_m = rng.normal(0.0, 10.0, size=7)
    pars_scalar = {"tau0_sq": tau0_sq, "tau1_sq": 0.0, "ell": 2.0, "sigma_eps2": sig2, "kernel": "matern32"}
    mean_hgp, var_hgp = hgp_predict(Z_m, e_m, Z_t, pars_scalar)
    lam = 7 * tau0_sq / (sig2 + 7 * tau0_sq)
    mean_blup = np.full(4, lam * e_m.mean())
    var_blup = np.full(4, sig2 + tau0_sq / (1.0 + 7 * tau0_sq / sig2))
    max_mean_diff = float(np.max(np.abs(mean_hgp - mean_blup)))
    max_var_diff = float(np.max(np.abs(var_hgp - var_blup)))
    assert max_mean_diff < 1e-11 and max_var_diff < 1e-11

    # 2. Monte-Carlo verification of exact HGP-Cal risk vs Scalar BLUP plateau under true tau1_sq > 0
    true_tau0, true_tau1, true_sig, true_ell = 100.0, 80.0, 30.0, 1.8
    pars_true = {"tau0_sq": true_tau0, "tau1_sq": true_tau1, "ell": true_ell, "sigma_eps2": true_sig, "kernel": "matern32"}
    m = 8
    Z_design = rng.normal(0.0, 1.0, size=(m + 1, 3))
    Z_cal, Z_eval = Z_design[:m], Z_design[m:]
    D_all = cdist(Z_design, Z_design, metric="euclidean")
    Cov = true_tau0 + kern_m32(D_all, true_tau1, true_ell)
    Cov[np.diag_indices(m + 1)] += true_sig
    L = np.linalg.cholesky(Cov)

    # Exact analytical HGP risk for Z_eval given Z_cal
    _, var_exact = hgp_predict(Z_cal, np.zeros(m), Z_eval, pars_true)
    exact_hgp_mse = float(var_exact[0])

    # Analytical scalar BLUP risk under true non-zero tau1_sq (with sigma_eff = sig + tau1)
    # Draw M = 100,000 exact multivariate normal realizations
    M_mc = 100000
    E_mc = rng.normal(0.0, 1.0, size=(M_mc, m + 1)) @ L.T
    e_cal_mc = E_mc[:, :m]
    e_eval_mc = E_mc[:, m]

    # HGP linear weights w_hgp = K_tm @ K_mm^{-1}
    D_mm = D_all[:m, :m]
    K_mm = true_tau0 + kern_m32(D_mm, true_tau1, true_ell)
    K_mm[np.diag_indices(m)] += true_sig
    D_tm = D_all[m:, :m]
    K_tm = true_tau0 + kern_m32(D_tm, true_tau1, true_ell)
    w_hgp = cho_solve(cho_factor(K_mm, lower=True), K_tm.T).T[0]
    pred_hgp_mc = e_cal_mc @ w_hgp
    mc_hgp_mse = float(np.mean((e_eval_mc - pred_hgp_mc) ** 2))

    # Scalar BLUP using sigma_eff = true_sig + true_tau1
    lam_eff = m * true_tau0 / ((true_sig + true_tau1) + m * true_tau0)
    pred_blup_mc = lam_eff * e_cal_mc.mean(axis=1)
    mc_blup_mse = float(np.mean((e_eval_mc - pred_blup_mc) ** 2))
    rel_err_hgp = abs(mc_hgp_mse - exact_hgp_mse) / exact_hgp_mse
    assert rel_err_hgp < 0.01, (mc_hgp_mse, exact_hgp_mse)

    # 3. Known-truth HGP-REML parameter recovery test (10 synthetic datasets, S=80 studies x 12 rows)
    rec_tau0, rec_tau1, rec_sig, rec_ell, rec_phi = [], [], [], [], []
    for sim in range(10):
        S, ns = 80, 12
        Z_list, e_list, g_list = [], [], []
        for s in range(S):
            Zs = rng.normal(0.0, 1.0, size=(ns, 4))
            Ds = cdist(Zs, Zs, metric="euclidean")
            Cs = true_tau0 + kern_m32(Ds, true_tau1, true_ell)
            Cs[np.diag_indices(ns)] += true_sig
            es = np.linalg.cholesky(Cs) @ rng.normal(0.0, 1.0, size=ns)
            Z_list.append(Zs)
            e_list.append(es)
            g_list.extend([f"s{s}"] * ns)
        p_hat = fit_hgp_reml(np.vstack(Z_list), np.concatenate(e_list), np.array(g_list, dtype=object), kernel="matern32")
        rec_tau0.append(p_hat["tau0_sq"])
        rec_tau1.append(p_hat["tau1_sq"])
        rec_sig.append(p_hat["sigma_eps2"])
        rec_ell.append(p_hat["ell"])
        rec_phi.append(p_hat["phi_offset"])

    summary = {
        "scalar_blup_degenerate_limit": {
            "max_mean_abs_diff": max_mean_diff,
            "max_var_abs_diff": max_var_diff,
            "passed": True,
        },
        "mc_risk_verification": {
            "M_samples": M_mc,
            "exact_hgp_mse": exact_hgp_mse,
            "mc_hgp_mse": mc_hgp_mse,
            "relative_error_pct": 100.0 * rel_err_hgp,
            "mc_scalar_blup_mse": mc_blup_mse,
            "hgp_gain_over_blup_mse": mc_blup_mse - mc_hgp_mse,
            "passed": True,
        },
        "known_truth_reml_recovery_10sims": {
            "true": {"tau0_sq": true_tau0, "tau1_sq": true_tau1, "sigma_eps2": true_sig, "ell": true_ell, "phi_offset": true_tau0 / (true_tau0 + true_tau1)},
            "mean_est": {
                "tau0_sq": float(np.mean(rec_tau0)),
                "tau1_sq": float(np.mean(rec_tau1)),
                "sigma_eps2": float(np.mean(rec_sig)),
                "ell": float(np.mean(rec_ell)),
                "phi_offset": float(np.mean(rec_phi)),
            },
            "sd_est": {
                "tau0_sq": float(np.std(rec_tau0, ddof=1)),
                "tau1_sq": float(np.std(rec_tau1, ddof=1)),
                "sigma_eps2": float(np.std(rec_sig, ddof=1)),
                "ell": float(np.std(rec_ell, ddof=1)),
                "phi_offset": float(np.std(rec_phi, ddof=1)),
            },
        },
    }
    (OUT / "theory_verification_v10.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
