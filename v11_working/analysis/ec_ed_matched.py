"""E-C + E-D (matched-record part).

E-C: compare training-only HGP-Cal (on cached study-disjoint HGB predictions) against
     label-aware random retraining (MERF = RF + study random intercept; GPBoost = boosting +
     study random intercept), against label-blind random HGB, and against a parameter-free
     3-NN mate-residual correction. All on identical eligible matched rows.
E-D: coverage / width of the LOO-studentized 95% intervals stratified by mate count m.

Reuses v10 training-only REML parameters (no REML refit) and v5 cached predictions
(no model retraining). Writes only to v11_working/results/.
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
import json
import time
import concurrent.futures
import numpy as np
from scipy.spatial.distance import cdist
from scipy.linalg import cho_factor, cho_solve

from common import (V5, V6, V7, V10, OUT, PRIMARY, M_BINS, Z95, load_corpus, mixtures,
                    fit_transform_train_only, m_to_bin, matern, cluster_boot)

VARIANTS = ["excluded_mates", "strict_common_cohort"]
COLS = ["A", "B", "HGP", "C_HGB", "C_MERF", "C_GPB", "KNN3",
        "hgp_cov", "hgp_w", "blup_cov", "blup_w"]


def random_preds(ds, fam, rep, n):
    out = np.full(n, np.nan)
    for rf in range(5):
        p = V5 / "results/cells" / f"{ds}_record_{fam}_r{rep:02d}_f{rf}.npz"
        if p.exists():
            with np.load(p, allow_pickle=False) as z:
                out[z["row"]] = z["prediction"]
    return out


def job(args):
    ds, rep, pars_all = args
    X, y, g = load_corpus(ds)
    mix = mixtures(X, ds)
    n = len(y)
    z = np.load(V7 / "results/matched" / f"{ds}_HGB_r{rep:02d}.npz", allow_pickle=True)
    row, sfold, rfold = z["row"], z["study_fold"], z["record_fold"]
    gp = np.empty(n); gp[row] = z["group_prediction"]
    c_hgb = np.empty(n); c_hgb[row] = z["random_prediction"]
    c_merf = random_preds(ds, "MERF", rep, n)
    c_gpb = random_preds(ds, "GPBoost", rep, n)

    Zf = {}
    for sf in range(5):
        tr = np.load(V6 / "results/variance" / f"{ds}_HGB_r{rep:02d}_f{sf}.npz")["train"]
        Zf[sf] = fit_transform_train_only(X[tr], X)[1]
    rtr = {}
    for rf in range(5):
        with np.load(V5 / "results/cells" / f"{ds}_record_HGB_r{rep:02d}_f{rf}.npz") as zz:
            tr_c = zz["train_indices"]
        for grp in np.unique(g[tr_c]):
            rtr[(rf, str(grp))] = tr_c[g[tr_c] == grp]

    res = {}
    for var in VARIANTS:
        valid = z[f"{var}_valid"]
        Bsq, Bth, mcnt = z[f"{var}_B"], z[f"{var}_theory"], z[f"{var}_m"]
        recs = []
        for i in np.flatnonzero(valid):
            r = int(row[i]); sf = int(sfold[i]); grp = str(z["group"][i])
            mates = rtr[(int(rfold[i]), grp)]
            mates = mates[mix[mates] != mix[r]]
            pars = pars_all[f"{ds}_HGB_r{rep:02d}_f{sf}"]
            Zm, zt = Zf[sf][mates], Zf[sf][r]
            em = y[mates] - gp[mates]
            K = matern(cdist(Zm, Zm), pars); K[np.diag_indices(len(mates))] += pars["sigma_eps2"]
            d = np.linalg.norm(Zm - zt, axis=1)
            kt = matern(d, pars)
            c, low = cho_factor(K, lower=True, check_finite=False)
            mean_e = float(kt @ cho_solve((c, low), em, check_finite=False))
            v = max(pars["tau0_sq"] + pars["tau1_sq"] + pars["sigma_eps2"]
                    - float(kt @ cho_solve((c, low), kt, check_finite=False)), 1e-9)
            err = y[r] - gp[r] - mean_e
            nn = np.argsort(d, kind="stable")[:3]
            knn_err = y[r] - gp[r] - float(em[nn].mean())
            q_h, q_b = pars["q95_loo_hgp"], pars["q95_loo_blup"]
            vb = max(float(Bth[i]), 1e-9)
            recs.append([grp, int(mcnt[i]),
                         float(z["A"][i]), float(Bsq[i]), err * err,
                         (y[r] - c_hgb[r]) ** 2, (y[r] - c_merf[r]) ** 2, (y[r] - c_gpb[r]) ** 2,
                         knn_err ** 2,
                         float(abs(err) <= q_h * np.sqrt(v)), 2 * q_h * np.sqrt(v),
                         float(np.sqrt(max(Bsq[i], 0)) <= q_b * np.sqrt(vb)), 2 * q_b * np.sqrt(vb)])
            # sanity: cached C squared error must equal recomputed one
            assert abs(recs[-1][5] - float(z["C"][i])) < 1e-6
        res[var] = recs
    return ds, rep, res


def summarize(rows, key):
    """rows: list of [grp, m, *COLS]. Returns study-equal & record-weighted stats."""
    # rows: [grp, m, *COLS, rep]. Study-equal follows the locked v8 order: mean within
    # (study, repetition), then over repetitions within study, then equally over studies.
    grps = sorted(set(r[0] for r in rows))
    gi = {s: j for j, s in enumerate(grps)}
    p = len(COLS)
    sums = np.zeros((len(grps), p)); cnt = np.zeros(len(grps))
    sr = {}
    for r in rows:
        j = gi[r[0]]; v = np.array(r[2:-1], dtype=float)
        sums[j] += v; cnt[j] += 1
        acc = sr.setdefault((j, r[-1]), [np.zeros(p), 0]); acc[0] += v; acc[1] += 1
    per_rep = {}
    for (j, _), (sv, c) in sr.items():
        per_rep.setdefault(j, []).append(sv / c)
    means = np.array([np.mean(per_rep[j], axis=0) for j in range(len(grps))])
    out = {"studies": len(grps), "row_repeats": int(cnt.sum())}
    for w_name, mat, agg in (
        ("study_equal", means, lambda v: v),
        ("record_weighted", np.c_[sums, cnt], lambda v: v[:p] / v[p]),
    ):
        mv = agg(mat.mean(axis=0))
        d = {c: float(mv[k]) for k, c in enumerate(COLS)}
        for comp in ("C_HGB", "C_MERF", "C_GPB", "KNN3", "B"):
            kc = COLS.index(comp); kh = COLS.index("HGP")
            d[f"HGP_minus_{comp}"] = float(mv[kh] - mv[kc])
            d[f"HGP_minus_{comp}_CI95"] = cluster_boot(
                mat, lambda v, kc=kc, kh=kh: (agg(v)[kh] - agg(v)[kc]), f"{key}|{w_name}|{comp}")
        kA, kh = COLS.index("A"), COLS.index("HGP")
        for comp in ("C_HGB", "C_MERF", "C_GPB"):
            kc = COLS.index(comp)
            d[f"rho_HGP_vs_{comp}"] = float((mv[kA] - mv[kh]) / (mv[kA] - mv[kc]))
        out[w_name] = d
    return out


def main():
    t0 = time.time()
    pars_all = json.loads((V10 / "results/hgp_reml_params.json").read_text(encoding="utf-8"))
    jobs = []
    for ds in PRIMARY:
        for rep in range(20):
            sub = {f"{ds}_HGB_r{rep:02d}_f{f}": pars_all[f"{ds}_HGB_r{rep:02d}_f{f}"] for f in range(5)}
            jobs.append((ds, rep, sub))
    allres = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=10) as pool:
        for i, r in enumerate(pool.map(job, jobs), 1):
            allres.append(r)
            if i % 10 == 0:
                print(f"{i}/{len(jobs)} {time.time()-t0:.0f}s", flush=True)

    summary, strata = {}, []
    for ds in PRIMARY:
        for var in VARIANTS:
            rows = [x + [rep] for (d, rep, res) in allres if d == ds for x in res[var]]
            summary[f"{ds}|{var}|all_rows_no_GPB"] = summarize(
                [r[:7] + [0.0] + r[8:] for r in rows], f"{ds}|{var}|all")  # C_GPB column zeroed: ignore
            gpb_rows = [r for r in rows if np.isfinite(r[7])]
            summary[f"{ds}|{var}|GPB_common"] = summarize(gpb_rows, f"{ds}|{var}|gpb")
            summary[f"{ds}|{var}|GPB_common"]["fraction_rows_with_GPB"] = len(gpb_rows) / len(rows)
            for b in M_BINS:
                br = [r for r in rows if m_to_bin(r[1]) == b]
                if not br:
                    continue
                grps = sorted(set(r[0] for r in br))
                per = np.array([np.mean([np.mean([r[2:-1] for r in br if r[0] == s and r[-1] == rp], axis=0)
                                for rp in sorted(set(r[-1] for r in br if r[0] == s))], axis=0) for s in grps])
                mv = per.mean(axis=0)
                strata.append({"dataset": ds, "variant": var, "m_bin": b, "studies": len(grps),
                               "row_repeats": len(br),
                               **{c: float(mv[k]) for k, c in enumerate(COLS) if c != "C_GPB"}})
    (OUT / "ec_matched_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT / "ed_matched_m_strata.json").write_text(json.dumps(strata, indent=2), encoding="utf-8")
    print(f"done {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
