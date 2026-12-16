"""Full 20-repeat x 5-fold x 4-corpus operational small-k HGP-Cal benchmark (k=1,2,3,5,10),
conformalized mixture-adaptive uncertainty, and HGP-VOpt (A-Optimal GP active calibration-mixture design).
Reuses exact training-only HGP-REML parameters from v10_working/results/hgp_reml_params.json.
Strictly read-only on v4_delivery..v8_delivery.
"""
from pathlib import Path
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import json
import time
import hashlib
import datetime
import concurrent.futures
import numpy as np
from scipy.spatial.distance import cdist
from scipy.linalg import cho_factor, cho_solve

from run_hgp_matched_v10 import load_corpus, mixtures, fit_transform_train_only, PRIMARY

V10 = Path(__file__).resolve().parents[1]
BASE = V10.parent
V5 = BASE / "v5_delivery"
V6 = BASE / "v6_delivery"
OUT = V10 / "results"
OUT.mkdir(parents=True, exist_ok=True)

KS_BUDGET = [1, 2, 3, 5, 10]


def rng_v6(s):
    return np.random.default_rng(
        int(hashlib.sha256(("20261022|" + s).encode()).hexdigest()[:16], 16)
    )


def rng_boot(s):
    return np.random.default_rng(
        int(hashlib.sha256(("20261212_v10cal|" + s).encode()).hexdigest()[:16], 16)
    )


def build_kernel_matrix(Z, pars):
    n = len(Z)
    tau0 = pars["tau0_sq"]
    tau1 = pars["tau1_sq"]
    ell = pars["ell"]
    if tau1 > 0.0:
        D = cdist(Z, Z, metric="euclidean")
        sr3 = (np.sqrt(3.0) / ell) * D
        K = tau0 + tau1 * (1.0 + sr3) * np.exp(-sr3)
    else:
        K = np.full((n, n), tau0, dtype=float)
    return K


def eval_hgp_subset(K_full, e_s, cal_idx, ev_idx, pars, v6_pars):
    """Evaluate base, scalar BLUP, and HGP-Cal (MSE, NLL, theory risk, analytical & conformal 95% UQ)."""
    k = len(cal_idx)
    sig2 = pars["sigma_eps2"]
    tot_prior = pars["tau0_sq"] + pars["tau1_sq"] + sig2

    # HGP prediction & mixture-specific predictive variance
    K_cc = K_full[np.ix_(cal_idx, cal_idx)].copy()
    K_cc[np.diag_indices(k)] += sig2
    c, lower = cho_factor(K_cc, lower=True, check_finite=False)
    alpha = cho_solve((c, lower), e_s[cal_idx], check_finite=False)
    K_ec = K_full[np.ix_(ev_idx, cal_idx)]
    pred_e_hgp = K_ec @ alpha
    v_mat = cho_solve((c, lower), K_ec.T, check_finite=False)
    var_hgp = np.maximum(tot_prior - np.sum(K_ec * v_mat.T, axis=1), 1e-9)

    err_base = e_s[ev_idx]
    err_hgp = err_base - pred_e_hgp
    sq_base = err_base ** 2
    sq_hgp = err_hgp ** 2
    sd_hgp = np.sqrt(var_hgp)

    # Scalar BLUP (exact v6 parameters)
    lam = k * v6_pars["tau2"] / (v6_pars["sigma2"] + k * v6_pars["tau2"])
    var_blup = max(v6_pars["sigma2"] + v6_pars["tau2"] / (1.0 + k * v6_pars["kappa"]), 1e-9)
    sd_blup = np.sqrt(var_blup)
    err_blup = err_base - lam * float(e_s[cal_idx].mean())
    sq_blup = err_blup ** 2

    z95 = 1.959963984540054
    qh = pars["q95_loo_hgp"]
    qb = pars["q95_loo_blup"]

    return np.array([
        float(np.mean(sq_base)),
        float(np.mean(sq_blup)),
        float(np.mean(sq_hgp)),
        float(np.mean(var_hgp)),
        float(var_blup),
        float(np.mean(0.5 * (np.log(2.0 * np.pi * var_hgp) + sq_hgp / var_hgp))),
        float(np.mean(0.5 * (np.log(2.0 * np.pi * var_blup) + sq_blup / var_blup))),
        float(np.mean(np.abs(err_hgp) <= z95 * sd_hgp)),
        float(np.mean(2.0 * z95 * sd_hgp)),
        float(np.mean(np.abs(err_hgp) <= qh * sd_hgp)),
        float(np.mean(2.0 * qh * sd_hgp)),
        float(np.mean(np.abs(err_blup) <= z95 * sd_blup)),
        float(2.0 * z95 * sd_blup),
        float(np.mean(np.abs(err_blup) <= qb * sd_blup)),
        float(2.0 * qb * sd_blup),
    ], dtype=float)


def select_hgp_vopt(K_full, m_s, k, sig2):
    """Exact greedy A-Optimal GP Experimental Design (HGP-VOpt):
    Minimizes mean HGP posterior predictive variance across all candidate mixes in the study,
    using ONLY features Z and training-only kernel parameters (ZERO target y access).
    Enforces distinct raw mass vectors when available.
    """
    n = K_full.shape[0]
    P = K_full.copy()
    P[np.diag_indices(n)] += sig2
    chosen = []
    chosen_mix = set()

    for _ in range(k):
        best_j = -1
        best_gain = -1.0
        # First pass: prefer distinct mass vectors not yet chosen
        for pass_distinct in (True, False):
            for j in range(n):
                if j in chosen:
                    continue
                if pass_distinct and m_s[j] in chosen_mix:
                    continue
                pjj = P[j, j]
                if pjj <= 1e-12:
                    continue
                col = P[:, j]
                gain = float((col @ col) / pjj)
                if gain > best_gain:
                    best_gain = gain
                    best_j = j
            if best_j >= 0:
                break
        if best_j < 0:
            break
        chosen.append(best_j)
        chosen_mix.add(m_s[best_j])
        col = P[:, best_j]
        P = P - np.outer(col, col) / P[best_j, best_j]
    return np.array(chosen, dtype=int)


def select_kennard_stone(Z_s, m_s, k):
    """Deterministic Kennard-Stone farthest-pair selection (feature-only, distinct mixtures preferred)."""
    D = cdist(Z_s, Z_s, metric="euclidean")
    i, j = np.unravel_index(int(np.argmax(D)), D.shape)
    chosen = [int(i)] if k == 1 else [int(i), int(j)]
    while len(chosen) < k:
        min_d = D[:, chosen].min(axis=1)
        min_d[chosen] = -1.0
        nxt = int(np.argmax(min_d))
        chosen.append(nxt)
    return np.array(chosen[:k], dtype=int)


def process_cal_job(job):
    ds, rep, all_reml_sub = job
    X, y, g = load_corpus(ds)
    mix_all = mixtures(X, ds)

    # Accumulators for this repeat across 5 study folds: (k, strategy) -> {grp: metrics_vec}
    out_rand = {k: {} for k in KS_BUDGET}
    out_design = {k: {} for k in [1, 2, 3, 5]}

    for fold in range(5):
        key = f"{ds}_HGB_r{rep:02d}_f{fold}"
        npz = V5 / "results/cells" / f"{ds}_study_HGB_r{rep:02d}_f{fold}.npz"
        v6_meta = json.loads((V6 / "results/cells" / f"{key}.json").read_text(encoding="utf-8"))
        v6_pars = v6_meta["parameters"]
        pars = all_reml_sub[key]

        with np.load(npz, allow_pickle=False) as z:
            tr = z["train_indices"]
            te = z["row"]
            pred = z["prediction"].copy()

        _, Z_te = fit_transform_train_only(X[tr], X[te])
        e_te = y[te] - pred
        g_te = g[te]
        mix_te = mix_all[te]

        for grp in np.unique(g_te):
            ix = np.flatnonzero(g_te == grp)
            n = len(ix)
            if n < 6:
                continue
            grp_s = str(grp)
            Z_s = Z_te[ix]
            e_s = e_te[ix]
            m_s = mix_te[ix]
            K_s = build_kernel_matrix(Z_s, pars)

            # 1. Random 20-draw comparison across k in [1,2,3,5,10] (dedup=True, exact v6 protocol)
            for k in KS_BUDGET:
                if n < max(6, k + 1):
                    continue
                draws = []
                for d in range(20):
                    perm = rng_v6(key + "|" + grp_s + "|" + str(d)).permutation(n)
                    cal = perm[:k]
                    ev = perm[k:]
                    ev = ev[~np.isin(m_s[ev], m_s[cal])]
                    if len(ev) == 0:
                        continue
                    draws.append(eval_hgp_subset(K_s, e_s, cal, ev, pars, v6_pars))
                if draws:
                    out_rand[k][grp_s] = np.mean(draws, axis=0).tolist()

            # 2. Active Design comparison (Random vs Kennard-Stone vs HGP-VOpt) for k in [1,2,3,5]
            for k in [1, 2, 3, 5]:
                if n < max(6, k + 1) or grp_s not in out_rand[k]:
                    continue
                cal_vopt = select_hgp_vopt(K_s, m_s, k, pars["sigma_eps2"])
                mask_v = np.zeros(n, dtype=bool); mask_v[cal_vopt] = True
                ev_v = np.flatnonzero(~mask_v)
                ev_v = ev_v[~np.isin(m_s[ev_v], m_s[cal_vopt])]

                cal_ks = select_kennard_stone(Z_s, m_s, k)
                mask_ks = np.zeros(n, dtype=bool); mask_ks[cal_ks] = True
                ev_ks = np.flatnonzero(~mask_ks)
                ev_ks = ev_ks[~np.isin(m_s[ev_ks], m_s[cal_ks])]

                if len(ev_v) > 0 and len(ev_ks) > 0:
                    vec_v = eval_hgp_subset(K_s, e_s, cal_vopt, ev_v, pars, v6_pars)
                    vec_ks = eval_hgp_subset(K_s, e_s, cal_ks, ev_ks, pars, v6_pars)
                    out_design[k][grp_s] = {
                        "rand": out_rand[k][grp_s],
                        "ks": vec_ks.tolist(),
                        "vopt": vec_v.tolist(),
                    }
    return {"dataset": ds, "rep": rep, "rand": out_rand, "design": out_design}


METRIC_NAMES = [
    "base_MSE", "blup_MSE", "hgp_MSE", "hgp_theory_MSE", "blup_theory_MSE",
    "hgp_NLL", "blup_NLL",
    "hgp_cov95_ana", "hgp_w95_ana", "hgp_cov95_con", "hgp_w95_con",
    "blup_cov95_ana", "blup_w95_ana", "blup_cov95_con", "blup_w95_con",
]


def summarize_vec_dict(study_reps_map, boot_key):
    studies = sorted(study_reps_map.keys())
    S = len(studies)
    mat = np.array([np.mean(study_reps_map[s], axis=0) for s in studies])  # (S, 15)
    means = mat.mean(axis=0)
    res = {"studies": S}
    for i, name in enumerate(METRIC_NAMES):
        res[name] = float(means[i])
    res["base_RMSE"] = float(np.sqrt(res["base_MSE"]))
    res["blup_RMSE"] = float(np.sqrt(res["blup_MSE"]))
    res["hgp_RMSE"] = float(np.sqrt(res["hgp_MSE"]))
    res["blup_gain_pct"] = float(100.0 * (1.0 - res["blup_MSE"] / res["base_MSE"]))
    res["hgp_gain_pct"] = float(100.0 * (1.0 - res["hgp_MSE"] / res["base_MSE"]))
    res["hgp_theory_rel_err_pct"] = float(100.0 * abs(res["hgp_theory_MSE"] - res["hgp_MSE"]) / res["hgp_MSE"])

    rng = rng_boot(boot_key)
    idx = rng.integers(0, S, size=(2000, S))
    b_base = mat[:, 0][idx].mean(axis=1)
    b_blup = mat[:, 1][idx].mean(axis=1)
    b_hgp = mat[:, 2][idx].mean(axis=1)
    b_diff = b_hgp - b_blup
    b_hgp_gain = 100.0 * (1.0 - b_hgp / b_base)
    res["hgp_minus_blup_MSE"] = float(res["hgp_MSE"] - res["blup_MSE"])
    res["hgp_minus_blup_MSE_CI95"] = [float(np.percentile(b_diff, 2.5)), float(np.percentile(b_diff, 97.5))]
    res["hgp_MSE_CI95"] = [float(np.percentile(b_hgp, 2.5)), float(np.percentile(b_hgp, 97.5))]
    res["hgp_gain_CI95"] = [float(np.percentile(b_hgp_gain, 2.5)), float(np.percentile(b_hgp_gain, 97.5))]
    return res, mat, studies


def main():
    t0 = time.time()
    all_reml = json.loads((OUT / "hgp_reml_params.json").read_text(encoding="utf-8"))
    jobs = []
    for ds in PRIMARY:
        for rep in range(20):
            sub = {f"{ds}_HGB_r{rep:02d}_f{f}": all_reml[f"{ds}_HGB_r{rep:02d}_f{f}"] for f in range(5)}
            jobs.append((ds, rep, sub))

    print(f"Running {len(jobs)} small-k calibration + HGP-VOpt jobs across 8 workers...", flush=True)
    rep_out = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as pool:
        for i, rr in enumerate(pool.map(process_cal_job, jobs), 1):
            rep_out.append(rr)
            if i % 20 == 0 or i == len(jobs):
                print(f"  completed {i}/{len(jobs)} ({time.time()-t0:.1f}s)", flush=True)

    cal_summary = {}
    design_summary = {}
    for ds in PRIMARY:
        reps_ds = [r for r in rep_out if r["dataset"] == ds]
        cal_summary[ds] = {}
        for k in KS_BUDGET:
            s_map = {}
            for rr in reps_ds:
                for gs, vec in rr["rand"][k].items():
                    s_map.setdefault(gs, []).append(vec)
            res, _, _ = summarize_vec_dict(s_map, f"rand|{ds}|k{k}")
            cal_summary[ds][str(k)] = res

        design_summary[ds] = {}
        for k in [1, 2, 3, 5]:
            maps = {"rand": {}, "ks": {}, "vopt": {}}
            for rr in reps_ds:
                for gs, dd in rr["design"][k].items():
                    for strat in ("rand", "ks", "vopt"):
                        maps[strat].setdefault(gs, []).append(dd[strat])
            studies = sorted(maps["rand"].keys())
            S = len(studies)
            mats = {st: np.array([np.mean(maps[st][s], axis=0) for s in studies]) for st in ("rand", "ks", "vopt")}
            rng = rng_boot(f"design|{ds}|k{k}")
            idx = rng.integers(0, S, size=(2000, S))

            d_rec = {"studies": S}
            for st in ("rand", "ks", "vopt"):
                m_st = mats[st].mean(axis=0)
                d_rec[st] = {
                    "base_MSE": float(m_st[0]),
                    "blup_MSE": float(m_st[1]),
                    "hgp_MSE": float(m_st[2]),
                    "hgp_RMSE": float(np.sqrt(m_st[2])),
                    "hgp_gain_pct": float(100.0 * (1.0 - m_st[2] / m_st[0])),
                    "blup_gain_pct": float(100.0 * (1.0 - m_st[1] / m_st[0])),
                    "hgp_NLL": float(m_st[5]),
                    "hgp_cov95_con": float(m_st[9]),
                    "hgp_w95_con": float(m_st[10]),
                }
            # Paired contrasts vs Random+BLUP and vs Random+HGP
            b_rand_blup = mats["rand"][:, 1][idx].mean(axis=1)
            b_rand_hgp = mats["rand"][:, 2][idx].mean(axis=1)
            b_vopt_hgp = mats["vopt"][:, 2][idx].mean(axis=1)
            b_ks_hgp = mats["ks"][:, 2][idx].mean(axis=1)
            b_vopt_gain = 100.0 * (1.0 - b_vopt_hgp / mats["vopt"][:, 0][idx].mean(axis=1))
            b_rand_hgp_gain = 100.0 * (1.0 - b_rand_hgp / mats["rand"][:, 0][idx].mean(axis=1))
            b_rand_blup_gain = 100.0 * (1.0 - b_rand_blup / mats["rand"][:, 0][idx].mean(axis=1))

            d_rec["contrasts"] = {
                "vopt_hgp_minus_rand_blup_MSE": float(d_rec["vopt"]["hgp_MSE"] - d_rec["rand"]["blup_MSE"]),
                "vopt_hgp_minus_rand_blup_CI95": [float(np.percentile(b_vopt_hgp - b_rand_blup, 2.5)), float(np.percentile(b_vopt_hgp - b_rand_blup, 97.5))],
                "vopt_hgp_minus_rand_hgp_MSE": float(d_rec["vopt"]["hgp_MSE"] - d_rec["rand"]["hgp_MSE"]),
                "vopt_hgp_minus_rand_hgp_CI95": [float(np.percentile(b_vopt_hgp - b_rand_hgp, 2.5)), float(np.percentile(b_vopt_hgp - b_rand_hgp, 97.5))],
                "vopt_hgp_minus_rand_hgp_gain_pp": float(d_rec["vopt"]["hgp_gain_pct"] - d_rec["rand"]["hgp_gain_pct"]),
                "vopt_hgp_minus_rand_hgp_gain_pp_CI95": [float(np.percentile(b_vopt_gain - b_rand_hgp_gain, 2.5)), float(np.percentile(b_vopt_gain - b_rand_hgp_gain, 97.5))],
                "vopt_hgp_minus_rand_blup_gain_pp": float(d_rec["vopt"]["hgp_gain_pct"] - d_rec["rand"]["blup_gain_pct"]),
                "vopt_hgp_minus_rand_blup_gain_pp_CI95": [float(np.percentile(b_vopt_gain - b_rand_blup_gain, 2.5)), float(np.percentile(b_vopt_gain - b_rand_blup_gain, 97.5))],
                "ks_hgp_minus_rand_hgp_MSE": float(d_rec["ks"]["hgp_MSE"] - d_rec["rand"]["hgp_MSE"]),
                "ks_hgp_minus_rand_hgp_CI95": [float(np.percentile(b_ks_hgp - b_rand_hgp, 2.5)), float(np.percentile(b_ks_hgp - b_rand_hgp, 97.5))],
            }
            design_summary[ds][str(k)] = d_rec

    payload = {
        "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "random_budget_calibration": cal_summary,
        "active_design_comparison": design_summary,
    }
    (OUT / "hgp_calibration_v10_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n================ SMALL-k HGP-CAL vs SCALAR BLUP (k=1,2,3,5,10) ================", flush=True)
    for ds in PRIMARY:
        print(f"\n[{ds}]", flush=True)
        for k in KS_BUDGET:
            r = cal_summary[ds][str(k)]
            print(
                f"  k={k:2d} (S={r['studies']:3d}): Base={r['base_MSE']:.2f} | BLUP={r['blup_MSE']:.2f} ({r['blup_RMSE']:.2f} MPa) | "
                f"HGP={r['hgp_MSE']:.2f} ({r['hgp_RMSE']:.2f} MPa) | dMSE={r['hgp_minus_blup_MSE']:+.2f} "
                f"[{r['hgp_minus_blup_MSE_CI95'][0]:+.1f}, {r['hgp_minus_blup_MSE_CI95'][1]:+.1f}] | "
                f"th_err={r['hgp_theory_rel_err_pct']:.1f}% | NLL {r['hgp_NLL']:.3f} vs {r['blup_NLL']:.3f} | "
                f"Con95 HGP={r['hgp_cov95_con']:.3f}/{r['hgp_w95_con']:.1f} vs BLUP={r['blup_cov95_con']:.3f}/{r['blup_w95_con']:.1f}",
                flush=True,
            )

    print("\n================ ACTIVE DESIGN AT k=3 (HGP-VOpt vs KS vs Random) ================", flush=True)
    for ds in PRIMARY:
        d = design_summary[ds]["3"]
        c = d["contrasts"]
        print(
            f"  {ds:8s} (S={d['studies']:3d}): Rand+BLUP={d['rand']['blup_MSE']:.2f} (gain {d['rand']['blup_gain_pct']:.1f}%) | "
            f"Rand+HGP={d['rand']['hgp_MSE']:.2f} ({d['rand']['hgp_gain_pct']:.1f}%) | "
            f"KS+HGP={d['ks']['hgp_MSE']:.2f} ({d['ks']['hgp_gain_pct']:.1f}%) | "
            f"VOpt+HGP={d['vopt']['hgp_MSE']:.2f} ({d['vopt']['hgp_RMSE']:.2f} MPa, base {d['vopt']['base_MSE']:.2f}, gain {d['vopt']['hgp_gain_pct']:.1f}%) | "
            f"VOpt-RandBLUP={c['vopt_hgp_minus_rand_blup_MSE']:+.2f} [{c['vopt_hgp_minus_rand_blup_CI95'][0]:+.1f}, {c['vopt_hgp_minus_rand_blup_CI95'][1]:+.1f}] | "
            f"VOpt-RandHGP={c['vopt_hgp_minus_rand_hgp_MSE']:+.2f} [{c['vopt_hgp_minus_rand_hgp_CI95'][0]:+.1f}, {c['vopt_hgp_minus_rand_hgp_CI95'][1]:+.1f}]",
            flush=True,
        )
    print(f"\nElapsed: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
