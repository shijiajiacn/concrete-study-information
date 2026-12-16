"""T2 (PREREG_v11_EXT.md): chronological validation on studies published after the training studies."""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
import csv
import json
import time
import collections
import concurrent.futures
import numpy as np
from scipy.spatial.distance import cdist
from scipy.linalg import cho_factor, cho_solve
from sklearn.model_selection import KFold
from sklearn.ensemble import HistGradientBoostingRegressor

from common import (V5, V7, OUT, PRIMARY, load_corpus, mixtures, fit_transform_train_only,
                    matern, rng_of)
from run_hgp_matched_v10 import fit_hgp_reml

SEED = 20261009
KS = [1, 3, 5]
DRAWS = 20
SHARES = [0.3, 0.2, 0.4]


def hgb():
    return HistGradientBoostingRegressor(max_iter=200, learning_rate=.06, max_leaf_nodes=15, l2_regularization=1,
                                         early_stopping=False, random_state=SEED)


def gpb_fit_predict(a, y, g, z, h, cfg):
    import gpboost as gpb
    rate, rounds, leaves = cfg
    allg = np.unique(np.r_[g, h]); gt = np.searchsorted(allg, g); gz = np.searchsorted(allg, h)
    gp = gpb.GPModel(group_data=gt[:, None], likelihood="gaussian", num_parallel_threads=1, seed=SEED)
    m = gpb.train(dict(objective="regression_l2", learning_rate=rate, num_leaves=leaves, min_data_in_leaf=20,
                       lambda_l2=1, line_search_step_length=True, num_threads=1, verbose=-1, seed=SEED),
                  gpb.Dataset(a, label=y), num_boost_round=rounds, gp_model=gp)
    return np.asarray(m.predict(data=z, group_data_pred=gz[:, None], predict_var=False)["response_mean"])


def modal_gpb_cfg(ds):
    c = collections.Counter()
    for f in sorted((V5 / "results/cells").glob(f"{ds}_study_GPBoost_r*_f*.npz")):
        with np.load(f) as z:
            c[str(z["selected"])] += 1
    return tuple(json.loads(c.most_common(1)[0][0]))


def study_splits(g, rep):
    """v5 balanced study assignment (code copied from v5 common.splits, protocol='study')."""
    groups, c = np.unique(g, return_inverse=True); sizes = np.bincount(c); rng = np.random.default_rng(SEED + rep)
    totals = np.zeros(5, int); assign = np.zeros(len(groups), int)
    for j in rng.permutation(len(groups)):
        f = rng.choice(np.flatnonzero(totals == totals.min())); assign[j] = f; totals[f] += sizes[j]
    return [(np.flatnonzero(assign[c] != f), np.flatnonzero(assign[c] == f)) for f in range(5)]


def mse_rw_se(err2, g):
    return float(np.mean(err2)), float(np.mean([err2[g == s].mean() for s in np.unique(g)]))


def years(ds):
    rows = csv.DictReader(open(V7 / f"results/metadata/{ds}_studies.csv", encoding="utf-8"))
    return {r["group"]: int(float(r["year"])) for r in rows if r["year"] not in ("", "nan", "NA")}


def pick_cutoff(yr_by_study, share):
    ys = np.array(sorted(yr_by_study.values()))
    cands = np.unique(ys)
    best = min(cands, key=lambda Y: (abs(np.mean(ys > Y) - share), -Y))
    return int(best), float(np.mean(ys > best))


def job(args):
    ds, share = args
    t0 = time.time()
    X, y, g = load_corpus(ds)
    mix = mixtures(X, ds)
    yr = years(ds)
    Y, real_share = pick_cutoff({s: v for s, v in yr.items() if s in set(g)}, share)
    dated = np.array([s in yr for s in g])
    gy = np.array([yr.get(s, -1) for s in g])
    tr = np.flatnonzero(dated & (gy <= Y)); fu = np.flatnonzero(dated & (gy > Y))
    out = dict(dataset=ds, target_share=share, cutoff_year=Y, future_study_share=real_share,
               train_records=int(len(tr)), train_studies=int(len(np.unique(g[tr]))),
               future_records=int(len(fu)), future_studies=int(len(np.unique(g[fu]))))

    # internal CV estimates on training period
    cv = {"random": [], "study": []}
    for rep in range(5):
        for mode in ("random", "study"):
            sp = (list(KFold(5, shuffle=True, random_state=SEED + rep).split(tr)) if mode == "random"
                  else study_splits(g[tr], rep))
            pred = np.empty(len(tr))
            for it, iv in sp:
                a, z = fit_transform_train_only(X[tr[it]], X[tr[iv]])
                pred[iv] = hgb().fit(a, y[tr[it]]).predict(z)
            if mode == "study" and rep == 0:
                oof_study = pred.copy()
            cv[mode].append(mse_rw_se((y[tr] - pred) ** 2, g[tr]))
    for mode in cv:
        arr = np.array(cv[mode])
        out[f"cv_{mode}_rw"], out[f"cv_{mode}_se"] = float(arr[:, 0].mean()), float(arr[:, 1].mean())

    # base model on the whole training period, future error
    A_tr, Z_fu = fit_transform_train_only(X[tr], X[fu])
    base = hgb().fit(A_tr, y[tr]).predict(Z_fu)
    e_fu = y[fu] - base
    out["future_rw"], out["future_se"] = mse_rw_se(e_fu ** 2, g[fu])
    for w in ("rw", "se"):
        out[f"T2_1_logratio_random_{w}"] = float(np.log(out[f"cv_random_{w}"] / out[f"future_{w}"]))
        out[f"T2_1_logratio_study_{w}"] = float(np.log(out[f"cv_study_{w}"] / out[f"future_{w}"]))

    # training-only REML on study-disjoint OOF residuals
    pars = fit_hgp_reml(A_tr, y[tr] - oof_study, g[tr])
    out["reml"] = {k: float(v) for k, v in pars.items()}
    tau2, sig2s = pars["scalar_tau2"], pars["scalar_sigma2"]

    # calibration on future studies with >= 6 records
    fg = g[fu]
    elig = [s for s in np.unique(fg) if (fg == s).sum() >= 6]
    loc = {s: np.flatnonzero(fg == s) for s in elig}
    Kst = {s: matern(cdist(Z_fu[loc[s]], Z_fu[loc[s]]), pars) for s in elig}
    cfg = modal_gpb_cfg(ds)
    out["gpb_config"] = list(cfg); out["calibration_studies"] = len(elig)
    per = {k: {s: [] for s in elig} for k in KS}   # per draw: [base, B, HGP, HGB_rt, GPB_rt]
    for d in range(DRAWS):
        perms = {s: rng_of(f"T2|{ds}|{share}|{s}|{d}").permutation(len(loc[s])) for s in elig}
        for k in KS:
            cal = {s: perms[s][:k] for s in elig}
            ev = {}
            for s in elig:
                e_ = perms[s][k:]
                ms = mix[fu[loc[s]]]
                ev[s] = e_[~np.isin(ms[e_], ms[cal[s]])]
            cal_rows = np.concatenate([fu[loc[s][cal[s]]] for s in elig])
            ev_rows = np.concatenate([fu[loc[s][ev[s]]] for s in elig])
            tr2 = np.r_[tr, cal_rows]
            a2, z2 = fit_transform_train_only(X[tr2], X[ev_rows])
            p_hgb = hgb().fit(a2, y[tr2]).predict(z2)
            p_gpb = gpb_fit_predict(a2, y[tr2], g[tr2], z2, g[ev_rows], cfg)
            pos = 0
            for s in elig:
                ne = len(ev[s])
                if ne == 0:
                    continue
                es = e_fu[loc[s]]; c_ = cal[s]; v_ = ev[s]
                lam = k * tau2 / (sig2s + k * tau2)
                err_b = es[v_] - lam * es[c_].mean()
                Kcc = Kst[s][np.ix_(c_, c_)].copy(); Kcc[np.diag_indices(k)] += pars["sigma_eps2"]
                cf = cho_factor(Kcc, lower=True, check_finite=False)
                err_h = es[v_] - Kst[s][np.ix_(v_, c_)] @ cho_solve(cf, es[c_], check_finite=False)
                yv = y[fu[loc[s][v_]]]
                per[k][s].append([np.mean(es[v_] ** 2), np.mean(err_b ** 2), np.mean(err_h ** 2),
                                  np.mean((yv - p_hgb[pos:pos + ne]) ** 2), np.mean((yv - p_gpb[pos:pos + ne]) ** 2)])
                pos += ne
            assert pos == len(ev_rows)
    out["per_study"] = {str(k): {s: np.mean(v, axis=0).tolist() for s, v in per[k].items() if v} for k in KS}
    out["seconds"] = time.time() - t0
    return out


NAMES = ["base", "B", "HGP", "HGB_retrain", "GPB_retrain"]


def boot(M, f, key):
    S = M.shape[0]
    idx = rng_of("T2boot|" + key).integers(0, S, size=(2000, S))
    v = np.array([f(M[i].mean(axis=0)) for i in idx])
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def main():
    jobs = [(ds, sh) for ds in PRIMARY for sh in SHARES]
    res = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=12) as pool:
        for r in pool.map(job, jobs):
            res.append(r); print(r["dataset"], r["target_share"], "Y", r["cutoff_year"], f"{r['seconds']:.0f}s", flush=True)
    summary = {}
    for r in res:
        key = f"{r['dataset']}|{r['target_share']}"
        cal = {}
        for k in KS:
            ps = r["per_study"][str(k)]
            M = np.array([ps[s] for s in sorted(ps)])
            mv = M.mean(axis=0)
            d = {n: float(mv[i]) for i, n in enumerate(NAMES)}
            d["studies"] = int(M.shape[0])
            for a_, b_ in (("HGP", "base"), ("HGP", "B"), ("HGP", "HGB_retrain"), ("HGP", "GPB_retrain"),
                           ("B", "GPB_retrain"), ("GPB_retrain", "HGB_retrain")):
                ia, ib = NAMES.index(a_), NAMES.index(b_)
                d[f"{a_}_minus_{b_}"] = float(mv[ia] - mv[ib])
                d[f"{a_}_minus_{b_}_CI95"] = boot(M, lambda v, ia=ia, ib=ib: v[ia] - v[ib], f"{key}|{k}|{a_}|{b_}")
            cal[str(k)] = d
        rr = {k: v for k, v in r.items() if k != "per_study"}
        rr["calibration"] = cal
        summary[key] = rr
    verdict = {}
    for ds in ["BCCD", "SCM", "RACclean"]:
        s = summary[f"{ds}|0.3"]
        verdict[ds] = {
            "T2_1_rw_study_closer": abs(s["T2_1_logratio_study_rw"]) < abs(s["T2_1_logratio_random_rw"]),
            "T2_1_se_study_closer": abs(s["T2_1_logratio_study_se"]) < abs(s["T2_1_logratio_random_se"]),
            "T2_2_HGP_lt_base_k3": s["calibration"]["3"]["HGP_minus_base_CI95"][1] < 0,
        }
    out = {"prereg": "PREREG_v11_EXT.md T2", "results": summary, "verdict": verdict}
    (OUT / "t2_temporal_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(verdict, indent=1))
    for key, s in summary.items():
        c3 = s["calibration"]["3"]
        print(key, "Y", s["cutoff_year"], "fut studies", s["future_studies"], "cal", s["calibration_studies"],
              "| cvR", round(s["cv_random_rw"], 1), "cvS", round(s["cv_study_rw"], 1), "fut", round(s["future_rw"], 1),
              "| k3", {n: round(c3[n], 1) for n in NAMES})


if __name__ == "__main__":
    main()
