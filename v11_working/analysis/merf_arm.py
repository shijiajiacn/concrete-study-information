"""MERF retraining arm (PREREG_v11_EXT_ADDENDUM.md).
R3-MERF: k=3, reps 0-4, 5 folds, draws 0-4 (same seeds as R3); all methods recomputed on this subset.
T2-MERF: primary cutoff, k=3, 20 draws (same seeds as T2); all methods recomputed."""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
import json
import time
import logging
import collections
import concurrent.futures
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.linalg import cho_factor, cho_solve

from common import (V5, V6, V10, OUT, PRIMARY, load_corpus, mixtures, fit_transform_train_only, matern, rng_of)
from t2_temporal import hgb, gpb_fit_predict, modal_gpb_cfg, study_splits, years, pick_cutoff, SEED
from run_hgp_matched_v10 import fit_hgp_reml

K = 3
NAMES = ["base", "B", "HGP", "HGB_retrain", "GPB_retrain", "MERF_retrain"]


def modal_merf_cfg(ds):
    c = collections.Counter()
    for f in sorted((V5 / "results/cells").glob(f"{ds}_study_MERF_r*_f*.npz")):
        with np.load(f) as z:
            c[str(z["selected"])] += 1
    return tuple(json.loads(c.most_common(1)[0][0]))


def merf_fit_predict(a, y, g, z, h, cfg):
    from merf import MERF
    from sklearn.ensemble import RandomForestRegressor
    logging.getLogger("merf.merf").setLevel(logging.ERROR)
    leaf, iters = cfg
    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=leaf, random_state=SEED, n_jobs=1)
    fit = MERF(fixed_effects_model=rf, max_iterations=iters).fit(a, np.ones((len(a), 1)), pd.Series(g), y)
    return np.asarray(fit.predict(z, np.ones((len(z), 1)), pd.Series(h)))


def calibrate(X, y, g, mix, tr, rows_t, e_t, Z_t, pars, tau2, sig2s, seed_fn, draws, gcfg, mcfg):
    """rows_t: target-study rows; e_t: base residuals; Z_t: standardized descriptors (training transform)."""
    gt = g[rows_t]
    elig = [s for s in np.unique(gt) if (gt == s).sum() >= 6]
    loc = {s: np.flatnonzero(gt == s) for s in elig}
    Kst = {s: matern(cdist(Z_t[loc[s]], Z_t[loc[s]]), pars) for s in elig}
    per = {s: [] for s in elig}
    for d in draws:
        perms = {s: seed_fn(s, d).permutation(len(loc[s])) for s in elig}
        cal = {s: perms[s][:K] for s in elig}
        ev = {}
        for s in elig:
            e_ = perms[s][K:]; ms = mix[rows_t[loc[s]]]
            ev[s] = e_[~np.isin(ms[e_], ms[cal[s]])]
        cal_rows = np.concatenate([rows_t[loc[s][cal[s]]] for s in elig])
        ev_rows = np.concatenate([rows_t[loc[s][ev[s]]] for s in elig])
        tr2 = np.r_[tr, cal_rows]
        a2, z2 = fit_transform_train_only(X[tr2], X[ev_rows])
        p_h = hgb().fit(a2, y[tr2]).predict(z2)
        p_g = gpb_fit_predict(a2, y[tr2], g[tr2], z2, g[ev_rows], gcfg)
        p_m = merf_fit_predict(a2, y[tr2], g[tr2], z2, g[ev_rows], mcfg)
        lam = K * tau2 / (sig2s + K * tau2)
        pos = 0
        for s in elig:
            ne = len(ev[s])
            if ne == 0:
                continue
            es = e_t[loc[s]]; c_ = cal[s]; v_ = ev[s]
            err_b = es[v_] - lam * es[c_].mean()
            Kcc = Kst[s][np.ix_(c_, c_)].copy(); Kcc[np.diag_indices(K)] += pars["sigma_eps2"]
            cf = cho_factor(Kcc, lower=True, check_finite=False)
            err_h = es[v_] - Kst[s][np.ix_(v_, c_)] @ cho_solve(cf, es[c_], check_finite=False)
            yv = y[rows_t[loc[s][v_]]]
            per[s].append([np.mean(es[v_] ** 2), np.mean(err_b ** 2), np.mean(err_h ** 2),
                           np.mean((yv - p_h[pos:pos + ne]) ** 2), np.mean((yv - p_g[pos:pos + ne]) ** 2),
                           np.mean((yv - p_m[pos:pos + ne]) ** 2)])
            pos += ne
        assert pos == len(ev_rows)
    return {str(s): np.mean(v, axis=0).tolist() for s, v in per.items() if v}


def r3_job(args):
    ds, rep, fold, pars, gcfg, mcfg = args
    X, y, g = load_corpus(ds); mix = mixtures(X, ds)
    key = f"{ds}_HGB_r{rep:02d}_f{fold}"
    with np.load(V5 / "results/cells" / f"{ds}_study_HGB_r{rep:02d}_f{fold}.npz", allow_pickle=False) as z:
        tr, te, pred = z["train_indices"], z["row"], z["prediction"].copy()
    v6 = json.loads((V6 / "results/cells" / f"{key}.json").read_text(encoding="utf-8"))["parameters"]
    _, Z_te = fit_transform_train_only(X[tr], X[te])
    res = calibrate(X, y, g, mix, tr, te, y[te] - pred, Z_te, pars, v6["tau2"], v6["sigma2"],
                    lambda s, d: rng_of(f"R3|{ds}|{rep}|{fold}|{s}|{d}"), range(5), gcfg, mcfg)
    return "R3", ds, rep, res


def t2_job(args):
    ds, gcfg, mcfg = args
    X, y, g = load_corpus(ds); mix = mixtures(X, ds)
    yr = years(ds)
    Y, _ = pick_cutoff({s: v for s, v in yr.items() if s in set(g)}, 0.3)
    dated = np.array([s in yr for s in g]); gy = np.array([yr.get(s, -1) for s in g])
    tr = np.flatnonzero(dated & (gy <= Y)); fu = np.flatnonzero(dated & (gy > Y))
    oof = np.empty(len(tr))
    for it, iv in study_splits(g[tr], 0):
        a, z = fit_transform_train_only(X[tr[it]], X[tr[iv]])
        oof[iv] = hgb().fit(a, y[tr[it]]).predict(z)
    A_tr, Z_fu = fit_transform_train_only(X[tr], X[fu])
    base = hgb().fit(A_tr, y[tr]).predict(Z_fu)
    pars = fit_hgp_reml(A_tr, y[tr] - oof, g[tr])
    res = calibrate(X, y, g, mix, tr, fu, y[fu] - base, Z_fu, pars, pars["scalar_tau2"], pars["scalar_sigma2"],
                    lambda s, d: rng_of(f"T2|{ds}|0.3|{s}|{d}"), range(20), gcfg, mcfg)
    return "T2", ds, None, res


def boot(M, f, key):
    S = M.shape[0]
    idx = rng_of("MERFboot|" + key).integers(0, S, size=(2000, S))
    v = np.array([f(M[i].mean(axis=0)) for i in idx])
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def summarize(acc, key):
    M = np.array([np.mean(acc[s], axis=0) for s in sorted(acc)])   # reps then studies (v8 order)
    mv = M.mean(axis=0)
    d = {n: float(mv[i]) for i, n in enumerate(NAMES)}
    d["studies"] = int(M.shape[0])
    gain = mv[0] - mv[NAMES.index("GPB_retrain")]
    for n in ("HGP", "B", "HGB_retrain", "MERF_retrain"):
        d[f"share_{n}_of_GPB_gain"] = float((mv[0] - mv[NAMES.index(n)]) / gain)
    for a_, b_ in (("HGP", "MERF_retrain"), ("GPB_retrain", "MERF_retrain"), ("HGP", "GPB_retrain"),
                   ("B", "MERF_retrain"), ("MERF_retrain", "HGB_retrain")):
        ia, ib = NAMES.index(a_), NAMES.index(b_)
        d[f"{a_}_minus_{b_}"] = float(mv[ia] - mv[ib])
        d[f"{a_}_minus_{b_}_CI95"] = boot(M, lambda v, ia=ia, ib=ib: v[ia] - v[ib], f"{key}|{a_}|{b_}")
    return d


def main():
    t0 = time.time()
    pars_all = json.loads((V10 / "results/hgp_reml_params.json").read_text(encoding="utf-8"))
    cfgs = {ds: (modal_gpb_cfg(ds), modal_merf_cfg(ds)) for ds in PRIMARY}
    jobs_t2 = [(t2_job, (ds, *cfgs[ds])) for ds in PRIMARY]
    jobs_r3 = [(r3_job, (ds, rep, f, pars_all[f"{ds}_HGB_r{rep:02d}_f{f}"], *cfgs[ds]))
               for ds in PRIMARY for rep in range(5) for f in range(5)]
    acc = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=12) as pool:
        futs = [pool.submit(fn, a) for fn, a in jobs_t2 + jobs_r3]
        for i, fu in enumerate(concurrent.futures.as_completed(futs), 1):
            kind, ds, rep, res = fu.result()
            for s, v in res.items():
                acc.setdefault((kind, ds), {}).setdefault(s, []).append(v)
            if i % 10 == 0 or kind == "T2":
                print(f"{i}/{len(futs)} {kind} {ds} {time.time()-t0:.0f}s", flush=True)
    out = {"prereg": "PREREG_v11_EXT_ADDENDUM.md", "configs": {ds: {"GPBoost": list(c[0]), "MERF": list(c[1])} for ds, c in cfgs.items()},
           "R3_k3_subset": {}, "T2_primary_k3": {}}
    for ds in PRIMARY:
        out["R3_k3_subset"][ds] = summarize(acc[("R3", ds)], f"R3|{ds}")
        out["T2_primary_k3"][ds] = summarize(acc[("T2", ds)], f"T2|{ds}")
    (OUT / "merf_arm_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    for part in ("R3_k3_subset", "T2_primary_k3"):
        for ds in PRIMARY:
            d = out[part][ds]
            print(part, ds, {n: round(d[n], 2) for n in NAMES}, "HGP-MERF", round(d["HGP_minus_MERF_retrain"], 2),
                  [round(x, 2) for x in d["HGP_minus_MERF_retrain_CI95"]], "share MERF", round(d["share_MERF_retrain_of_GPB_gain"], 3))
    print(f"done {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
