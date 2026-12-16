"""E-B + E-D (calibration part).

E-B: non-transductive evaluation of calibration-mixture selection. In every eligible target study and
     draw, the study's distinct mixtures are randomly split into a candidate pool and a
     disjoint verification set (no mixture appears in both). Selectors choose k mixtures
     from the pool only; all selectors are scored on the SAME verification rows.
       rand       : k random pool mixtures
       ks         : Kennard-Stone on pool features
       vopt_pool  : greedy A-optimal, objective = posterior variance over the POOL only
       vopt_trans : greedy A-optimal, candidates from pool but objective over pool+verification
                    (the transductive setting used in v10, for quantifying its optimism)
     Correctors: scalar BLUP, HGP-Cal, and a parameter-free 1-NN residual copy.
E-D: interval coverage/width by k on the verification rows.

Reuses v10 training-only REML parameters, v6 scalar parameters, v5 cached HGB study-disjoint
predictions. No retraining. Writes only to v11_working/results/.
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
import json
import time
import concurrent.futures
import numpy as np
from scipy.spatial.distance import cdist

from common import V5, V6, V10, OUT, PRIMARY, load_corpus, mixtures, fit_transform_train_only, rng_of, cluster_boot
import sys
sys.path.insert(0, str(V10 / "code"))
from run_hgp_calibration_v10 import eval_hgp_subset, build_kernel_matrix, select_kennard_stone  # noqa: E402

BUDGETS = [1, 2, 3, 5]
SELECTORS = ["rand", "ks", "vopt_pool", "vopt_trans"]
DRAWS = 20
# per-selector metric vector: base, blup, hgp, nn1, hgp_cov, hgp_w, blup_cov, blup_w
NM = 8


def vopt(K, sig2, cand, target, k, mix):
    """Greedy A-optimal: choose k from `cand` minimizing posterior variance trace over `target`."""
    P = K.copy(); P[np.diag_indices(len(K))] += sig2
    chosen, used = [], set()
    for _ in range(k):
        best, bg = -1, -1.0
        for pass_distinct in (True, False):
            for j in cand:
                if j in chosen or (pass_distinct and mix[j] in used) or P[j, j] <= 1e-12:
                    continue
                col = P[target, j]
                gain = float(col @ col) / P[j, j]
                if gain > bg:
                    bg, best = gain, j
            if best >= 0:
                break
        chosen.append(best); used.add(mix[best])
        col = P[:, best].copy()
        P -= np.outer(col, col) / col[best]
    return np.array(chosen, dtype=int)


def score(K, Z, e, cal, ev, pars, v6p):
    v = eval_hgp_subset(K, e, cal, ev, pars, v6p)
    d = cdist(Z[ev], Z[cal]).argmin(axis=1)
    nn1 = float(np.mean((e[ev] - e[cal][d]) ** 2))
    return [v[0], v[1], v[2], nn1, v[9], v[10], v[13], v[14]]


def job(args):
    ds, rep, pars_sub = args
    X, y, g = load_corpus(ds)
    mix_all = mixtures(X, ds)
    out = {k: {} for k in BUDGETS}  # k -> grp -> list over draws of {sel: vec}
    for fold in range(5):
        key = f"{ds}_HGB_r{rep:02d}_f{fold}"
        v6p = json.loads((V6 / "results/cells" / f"{key}.json").read_text(encoding="utf-8"))["parameters"]
        pars = pars_sub[key]
        with np.load(V5 / "results/cells" / f"{ds}_study_HGB_r{rep:02d}_f{fold}.npz") as z:
            tr, te, pred = z["train_indices"], z["row"], z["prediction"].copy()
        Z_te = fit_transform_train_only(X[tr], X[te])[1]
        e_te = y[te] - pred
        for grp in np.unique(g[te]):
            ix = np.flatnonzero(g[te] == grp)
            if len(ix) < 6:
                continue
            Z, e, mx = Z_te[ix], e_te[ix], mix_all[te][ix]
            umix = np.unique(mx)
            U = len(umix)
            K = build_kernel_matrix(Z, pars)
            for d in range(DRAWS):
                perm = rng_of(f"split|{key}|{grp}|{d}").permutation(U)
                pool_mix = set(umix[perm[: U // 2]])
                in_pool = np.array([m in pool_mix for m in mx])
                pool, ver = np.flatnonzero(in_pool), np.flatnonzero(~in_pool)
                n_pool_mix = U // 2
                for k in BUDGETS:
                    if n_pool_mix < k + 1 or len(ver) < 2:
                        continue
                    # random: k distinct pool mixtures, one row each
                    rr = rng_of(f"rand|{key}|{grp}|{d}|{k}")
                    first_row = {}
                    for j in rr.permutation(pool):
                        first_row.setdefault(mx[j], j)
                    cal_r = np.array(list(first_row.values())[:k], dtype=int)
                    ks_local = select_kennard_stone(Z[pool], mx[pool], k)
                    cal_ks = pool[ks_local]
                    cal_vp = vopt(K, pars["sigma_eps2"], pool, pool, k, mx)
                    cal_vt = vopt(K, pars["sigma_eps2"], pool, np.arange(len(ix)), k, mx)
                    rec = {}
                    for sel, cal in (("rand", cal_r), ("ks", cal_ks), ("vopt_pool", cal_vp), ("vopt_trans", cal_vt)):
                        rec[sel] = score(K, Z, e, cal, ver, pars, v6p)
                    out[k].setdefault(str(grp), []).append(rec)
    return ds, rep, out


def main():
    t0 = time.time()
    pa = json.loads((V10 / "results/hgp_reml_params.json").read_text(encoding="utf-8"))
    jobs = [(ds, rep, {f"{ds}_HGB_r{rep:02d}_f{f}": pa[f"{ds}_HGB_r{rep:02d}_f{f}"] for f in range(5)})
            for ds in PRIMARY for rep in range(20)]
    res = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=10) as pool:
        for i, r in enumerate(pool.map(job, jobs), 1):
            res.append(r)
            if i % 10 == 0:
                print(f"{i}/{len(jobs)} {time.time()-t0:.0f}s", flush=True)

    summary = {}
    for ds in PRIMARY:
        for k in BUDGETS:
            per = {}
            for d, _, out in res:
                if d != ds:
                    continue
                for grp, lst in out[k].items():
                    per.setdefault(grp, []).extend(lst)
            grps = sorted(per)
            # (S, n_sel*NM)
            mat = np.array([np.concatenate([np.mean([r[s] for r in per[gname]], axis=0) for s in SELECTORS])
                            for gname in grps])
            mv = mat.mean(axis=0)

            def col(sel, m):
                return SELECTORS.index(sel) * NM + m

            rec = {"studies": len(grps)}
            for s in SELECTORS:
                b = mv[col(s, 0)]
                rec[s] = {"base_MSE": b, "blup_MSE": mv[col(s, 1)], "hgp_MSE": mv[col(s, 2)],
                          "nn1_MSE": mv[col(s, 3)], "hgp_gain_pct": 100 * (1 - mv[col(s, 2)] / b),
                          "hgp_cov95": mv[col(s, 4)], "hgp_w95": mv[col(s, 5)],
                          "blup_cov95": mv[col(s, 6)], "blup_w95": mv[col(s, 7)]}
                rec[s] = {kk: float(vv) for kk, vv in rec[s].items()}
            assert np.allclose(mat[:, col("rand", 0)], mat[:, col("vopt_pool", 0)])  # same verification rows
            pairs = {
                "vopt_pool_hgp_minus_rand_hgp": (col("vopt_pool", 2), col("rand", 2)),
                "vopt_pool_hgp_minus_ks_hgp": (col("vopt_pool", 2), col("ks", 2)),
                "vopt_trans_hgp_minus_vopt_pool_hgp": (col("vopt_trans", 2), col("vopt_pool", 2)),
                "rand_hgp_minus_rand_blup": (col("rand", 2), col("rand", 1)),
                "rand_hgp_minus_rand_nn1": (col("rand", 2), col("rand", 3)),
                "vopt_pool_hgp_minus_rand_blup": (col("vopt_pool", 2), col("rand", 1)),
            }
            for name, (a, b) in pairs.items():
                rec[name] = float(mv[a] - mv[b])
                rec[name + "_CI95"] = cluster_boot(mat, lambda v, a=a, b=b: v[a] - v[b], f"{ds}|{k}|{name}")
            summary[f"{ds}|k{k}"] = rec
    (OUT / "eb_design_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"done {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
