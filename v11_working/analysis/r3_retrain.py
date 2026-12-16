"""R3 (PREREG_v11_EXT.md): correction of a frozen study-disjoint model versus retraining
with the same k target-study records (HGB without study identifier; GPBoost with study random intercept)."""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
import json
import time
import concurrent.futures
import numpy as np
from scipy.spatial.distance import cdist
from scipy.linalg import cho_factor, cho_solve

from common import (V5, V6, V10, OUT, PRIMARY, load_corpus, mixtures, fit_transform_train_only, matern, rng_of)
from t2_temporal import hgb, gpb_fit_predict, modal_gpb_cfg

KS = [1, 3, 5]
DRAWS = 10
NAMES = ["base", "B", "HGP", "HGB_retrain", "GPB_retrain"]


def job(args):
    ds, rep, pars_sub, cfg = args
    X, y, g = load_corpus(ds)
    mix = mixtures(X, ds)
    per = {k: {} for k in KS}
    for fold in range(5):
        key = f"{ds}_HGB_r{rep:02d}_f{fold}"
        with np.load(V5 / "results/cells" / f"{ds}_study_HGB_r{rep:02d}_f{fold}.npz", allow_pickle=False) as z:
            tr, te, pred = z["train_indices"], z["row"], z["prediction"].copy()
        v6 = json.loads((V6 / "results/cells" / f"{key}.json").read_text(encoding="utf-8"))["parameters"]
        pars = pars_sub[key]
        _, Z_te = fit_transform_train_only(X[tr], X[te])
        e_te = y[te] - pred
        gte = g[te]
        elig = [s for s in np.unique(gte) if (gte == s).sum() >= 6]
        loc = {s: np.flatnonzero(gte == s) for s in elig}
        Kst = {s: matern(cdist(Z_te[loc[s]], Z_te[loc[s]]), pars) for s in elig}
        for d in range(DRAWS):
            perms = {s: rng_of(f"R3|{ds}|{rep}|{fold}|{s}|{d}").permutation(len(loc[s])) for s in elig}
            for k in KS:
                cal = {s: perms[s][:k] for s in elig}
                ev = {}
                for s in elig:
                    e_ = perms[s][k:]; ms = mix[te[loc[s]]]
                    ev[s] = e_[~np.isin(ms[e_], ms[cal[s]])]
                cal_rows = np.concatenate([te[loc[s][cal[s]]] for s in elig])
                ev_rows = np.concatenate([te[loc[s][ev[s]]] for s in elig])
                tr2 = np.r_[tr, cal_rows]
                a2, z2 = fit_transform_train_only(X[tr2], X[ev_rows])
                p_hgb = hgb().fit(a2, y[tr2]).predict(z2)
                p_gpb = gpb_fit_predict(a2, y[tr2], g[tr2], z2, g[ev_rows], cfg)
                pos = 0
                lam = k * v6["tau2"] / (v6["sigma2"] + k * v6["tau2"])
                for s in elig:
                    ne = len(ev[s])
                    if ne == 0:
                        continue
                    es = e_te[loc[s]]; c_ = cal[s]; v_ = ev[s]
                    err_b = es[v_] - lam * es[c_].mean()
                    Kcc = Kst[s][np.ix_(c_, c_)].copy(); Kcc[np.diag_indices(k)] += pars["sigma_eps2"]
                    cf = cho_factor(Kcc, lower=True, check_finite=False)
                    err_h = es[v_] - Kst[s][np.ix_(v_, c_)] @ cho_solve(cf, es[c_], check_finite=False)
                    yv = y[te[loc[s][v_]]]
                    per[k].setdefault(str(s), []).append(
                        [np.mean(es[v_] ** 2), np.mean(err_b ** 2), np.mean(err_h ** 2),
                         np.mean((yv - p_hgb[pos:pos + ne]) ** 2), np.mean((yv - p_gpb[pos:pos + ne]) ** 2)])
                    pos += ne
                assert pos == len(ev_rows)
    # mean over draws within (study, rep)
    return ds, rep, {k: {s: np.mean(v, axis=0).tolist() for s, v in per[k].items()} for k in KS}


def boot(M, f, key):
    S = M.shape[0]
    idx = rng_of("R3boot|" + key).integers(0, S, size=(2000, S))
    v = np.array([f(M[i].mean(axis=0)) for i in idx])
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def main():
    t0 = time.time()
    pars_all = json.loads((V10 / "results/hgp_reml_params.json").read_text(encoding="utf-8"))
    jobs = []
    for ds in PRIMARY:
        cfg = modal_gpb_cfg(ds)
        for rep in range(20):
            sub = {f"{ds}_HGB_r{rep:02d}_f{f}": pars_all[f"{ds}_HGB_r{rep:02d}_f{f}"] for f in range(5)}
            jobs.append((ds, rep, sub, cfg))
    acc = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=12) as pool:
        for i, (ds, rep, res) in enumerate(pool.map(job, jobs), 1):
            for k, m in res.items():
                for s, v in m.items():
                    acc.setdefault((ds, k), {}).setdefault(s, []).append(v)
            if i % 10 == 0:
                print(f"{i}/{len(jobs)} {time.time()-t0:.0f}s", flush=True)
    summary = {}
    for ds in PRIMARY:
        summary[ds] = {"gpb_config": list(modal_gpb_cfg(ds))}
        for k in KS:
            st = acc[(ds, k)]
            M = np.array([np.mean(st[s], axis=0) for s in sorted(st)])   # v8 order: reps, then studies
            mv = M.mean(axis=0)
            d = {n: float(mv[i]) for i, n in enumerate(NAMES)}
            d["studies"] = int(M.shape[0])
            for a_, b_ in (("HGP", "HGB_retrain"), ("HGP", "GPB_retrain"), ("B", "GPB_retrain"),
                           ("B", "HGB_retrain"), ("HGP", "B"), ("GPB_retrain", "HGB_retrain")):
                ia, ib = NAMES.index(a_), NAMES.index(b_)
                d[f"{a_}_minus_{b_}"] = float(mv[ia] - mv[ib])
                d[f"{a_}_minus_{b_}_CI95"] = boot(M, lambda v, ia=ia, ib=ib: v[ia] - v[ib], f"{ds}|{k}|{a_}|{b_}")
            summary[ds][str(k)] = d
    (OUT / "r3_retrain_summary.json").write_text(json.dumps({"prereg": "PREREG_v11_EXT.md R3", "results": summary},
                                                            indent=2), encoding="utf-8")
    for ds in PRIMARY:
        for k in KS:
            d = summary[ds][str(k)]
            print(ds, k, {n: round(d[n], 1) for n in NAMES},
                  "HGP-GPB", round(d["HGP_minus_GPB_retrain"], 2), [round(x, 2) for x in d["HGP_minus_GPB_retrain_CI95"]],
                  "HGP-HGBrt", round(d["HGP_minus_HGB_retrain"], 2), [round(x, 2) for x in d["HGP_minus_HGB_retrain_CI95"]])
    print(f"done {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
