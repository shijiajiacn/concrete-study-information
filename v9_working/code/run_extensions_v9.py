"""Isolated v9 exploratory extensions (E3: 4-corpus 20-repeat fingerprint; E2: diverse-mix k=3 selection).
Strictly read-only on v4_delivery..v8_delivery. Writes only inside v9_working/extensions/.
Uses only Python stdlib + NumPy + SciPy (zero pandas/sklearn dependencies).
"""
from pathlib import Path
import csv
import json
import hashlib
import datetime
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

V9 = Path(__file__).resolve().parents[1]
BASE = V9.parent
V4 = BASE / "v4_delivery"
V5 = BASE / "v5_delivery"
V6 = BASE / "v6_delivery"
OUT = V9 / "extensions"
OUT.mkdir(parents=True, exist_ok=True)

PRIMARY = ["BCCD", "SCM", "AACclean", "RACclean"]


def read_csv_rows(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def to_float(val):
    if val is None or val == "" or val.lower() in ("nan", "na", "none"):
        return np.nan
    return float(val)


def load_corpus(name):
    if name == "BCCD":
        rows = [
            r
            for r in read_csv_rows(
                V4 / "inputs/v3/source_package/reproducibility/data/D28.csv"
            )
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
        cols = [
            c for c in all_rows[0].keys()
            if c not in ("source_study_id", "strength_cube_eq", "original_row")
        ]
    elif name == "RACclean":
        all_rows = read_csv_rows(V4 / "data/RAC.csv")
        idx = json.loads((V5 / "data/RACclean_rows.json").read_text(encoding="utf-8"))
        rows = [all_rows[i] for i in idx]
        cols = [
            c for c in all_rows[0].keys()
            if c not in ("source_study_id", "strength_cube_eq", "original_row")
        ]
    elif name == "SCM":
        meta = json.loads((V5 / "data/SCM_schema.json").read_text(encoding="utf-8"))
        rows = read_csv_rows(V5 / "data/SCM.csv")
        cols = meta["features"]
    else:
        raise ValueError(name)

    X = np.array([[to_float(r[c]) for c in cols] for r in rows], dtype=float)
    y = np.array([to_float(r["strength_cube_eq"]) for r in rows], dtype=float)
    g = np.array([str(r["source_study_id"]) for r in rows], dtype=object)
    return X, y, g, cols


def mixtures(X, name):
    ix = (
        list(range(10)) if name == "BCCD"
        else list(range(13)) if name.startswith("AAC")
        else [3, 4, 5, 6, 7, 8, 10] if name.startswith("RAC")
        else list(range(8))
    )
    out = []
    for row in X[:, ix]:
        parts = []
        for v in row:
            if np.isnan(v):
                parts.append("NA")
            else:
                parts.append(str(0.0 if v == 0 else v))
        out.append("|".join(parts))
    return np.array(out, dtype=object)


def fit_transform_train_only(X_tr, X_te):
    med = np.nanmedian(X_tr, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    A = np.where(np.isnan(X_tr), med, X_tr)
    Z = np.where(np.isnan(X_te), med, X_te)
    mu = A.mean(axis=0)
    sd = A.std(axis=0)
    sd = np.where(sd == 0.0, 1.0, sd)
    return (A - mu) / sd, (Z - mu) / sd


def rng_v6(s):
    return np.random.default_rng(
        int(hashlib.sha256(("20261022|" + s).encode()).hexdigest()[:16], 16)
    )


def rng_boot(s):
    return np.random.default_rng(
        int(hashlib.sha256(("20261212_v9|" + s).encode()).hexdigest()[:16], 16)
    )


def run_e3_fingerprints(datasets):
    """E3: 4-corpus 20-repeat x 5-fold 10-NN & 1-NN feature-space fingerprint diagnostic."""
    summary = {}
    for name in PRIMARY:
        X, y, g, cols = datasets[name]
        rep_metrics = []
        study_check_wj = []
        for rep in range(20):
            wj_list, pos_list, nn1_list, q_list, seff_list = [], [], [], [], []
            for fold in range(5):
                npz = V5 / "results/cells" / f"{name}_record_HGB_r{rep:02d}_f{fold}.npz"
                with np.load(npz, allow_pickle=False) as z:
                    tr = z["train_indices"]
                    te = z["row"]
                A, Z = fit_transform_train_only(X[tr], X[te])
                tree = cKDTree(A)
                _, idx = tree.query(Z, k=10)
                g_tr = g[tr]
                g_te = g[te]
                for i_local, nn_local in enumerate(idx):
                    nn_g = g_tr[nn_local]
                    target_g = g_te[i_local]
                    same = (nn_g == target_g)
                    wj = float(same.mean())
                    wj_list.append(wj)
                    pos_list.append(1.0 if same.any() else 0.0)
                    nn1_list.append(1.0 if nn_g[0] == target_g else 0.0)
                    _, counts = np.unique(nn_g, return_counts=True)
                    probs = counts / 10.0
                    q_val = float(np.sum(probs ** 2))
                    q_list.append(q_val)
                    seff_list.append(1.0 / q_val)

                # Sanity check on rep 0 study-disjoint fold: W_J must be 0.0
                if rep == 0:
                    npz_s = V5 / "results/cells" / f"{name}_study_HGB_r00_f{fold}.npz"
                    with np.load(npz_s, allow_pickle=False) as zs:
                        trs, tes = zs["train_indices"], zs["row"]
                    assert not (set(g[trs]) & set(g[tes]))
                    study_check_wj.append(0.0)

            rep_metrics.append({
                "rep": rep,
                "W_J": float(np.mean(wj_list)),
                "share_W_J_positive": float(np.mean(pos_list)),
                "nn1_same_study_acc": float(np.mean(nn1_list)),
                "q": float(np.mean(q_list)),
                "s_eff": float(np.mean(seff_list)),
                "median_s_eff": float(np.median(seff_list)),
            })

        agg = {
            "dataset": name,
            "records": int(len(y)),
            "studies": int(len(np.unique(g))),
            "predictors": int(X.shape[1]),
            "repeats": 20,
            "study_disjoint_W_J": float(np.mean(study_check_wj)),
        }
        for k in ["W_J", "share_W_J_positive", "nn1_same_study_acc", "q", "s_eff", "median_s_eff"]:
            vals = [m[k] for m in rep_metrics]
            agg[f"{k}_mean"] = float(np.mean(vals))
            agg[f"{k}_sd"] = float(np.std(vals, ddof=1))
        summary[name] = agg
        print(
            f"[E3] {name:8s}: share_pos={agg['share_W_J_positive_mean']*100:.1f}% "
            f"(SD {agg['share_W_J_positive_sd']*100:.2f}%), "
            f"W_J={agg['W_J_mean']:.3f}, 1-NN_acc={agg['nn1_same_study_acc_mean']*100:.1f}%, "
            f"s_eff={agg['s_eff_mean']:.2f}",
            flush=True,
        )
    return summary


def select_diverse_indices(Z_study, k, mode="medoid_maxmin"):
    """Select k distinct feature rows using ONLY standardized features Z_study (zero target access)."""
    n = Z_study.shape[0]
    D = cdist(Z_study, Z_study, metric="euclidean")
    if mode == "medoid_maxmin":
        # Start at medoid (most representative central mix), then greedily maximize min distance
        first = int(np.argmin(D.sum(axis=1)))
        chosen = [first]
    elif mode == "kennard_stone":
        # Classic Kennard-Stone: start from farthest pair (deterministic tie-break)
        i, j = np.unravel_index(int(np.argmax(D)), D.shape)
        chosen = [int(i)] if k == 1 else [int(i), int(j)]
    else:
        raise ValueError(mode)

    while len(chosen) < k:
        min_d = D[:, chosen].min(axis=1)
        min_d[chosen] = -1.0
        nxt = int(np.argmax(min_d))
        chosen.append(nxt)
    return np.array(chosen[:k], dtype=int)


def run_e2_diverse_calibration(datasets):
    """E2: Compare random k=3 vs feature-space diverse k=3 selection on saved v5 HGB study-disjoint cells."""
    results = {}
    k = 3
    for name in PRIMARY:
        X, y, g, _ = datasets[name]
        mix_all = mixtures(X, name)
        # Per-study accumulators across 20 repeats: study -> dict of lists over repeats
        per_study = {}

        for rep in range(20):
            for fold in range(5):
                key = f"{name}_HGB_r{rep:02d}_f{fold}"
                npz = V5 / "results/cells" / f"{name}_study_HGB_r{rep:02d}_f{fold}.npz"
                v6_json = V6 / "results/cells" / f"{key}.json"
                with np.load(npz, allow_pickle=False) as z:
                    tr = z["train_indices"]
                    te = z["row"]
                    pred = z["prediction"].copy()
                v6_meta = json.loads(v6_json.read_text(encoding="utf-8"))
                pars = v6_meta["parameters"]
                lam = k * pars["tau2"] / (pars["sigma2"] + k * pars["tau2"])

                _, Z_te = fit_transform_train_only(X[tr], X[te])
                e_te = y[te] - pred
                g_te = g[te]
                mix_te = mix_all[te]

                for grp in np.unique(g_te):
                    ix = np.flatnonzero(g_te == grp)
                    n = len(ix)
                    if n < 6:
                        continue
                    grp_str = str(grp)
                    Z_s = Z_te[ix]
                    e_s = e_te[ix]
                    m_s = mix_te[ix]

                    # 1. Exact v6 random baseline (20 seeded draws, dedup=True)
                    rand_totals = []
                    for d in range(20):
                        perm = rng_v6(key + "|" + grp_str + "|" + str(d)).permutation(ix)
                        cal = perm[:k]
                        ev = perm[k:]
                        ev = ev[~np.isin(mix_te[ev], mix_te[cal])]
                        if len(ev) == 0:
                            continue
                        b = float(e_te[cal].mean())
                        err = e_te[ev]
                        rand_totals.append((
                            float(np.mean(err ** 2)),
                            float(np.mean((err - lam * b) ** 2)),
                            float(np.mean((err - b) ** 2)),
                            int(len(ev)),
                        ))
                    if not rand_totals:
                        continue
                    r_base, r_blup, r_unsh, _ = np.mean(rand_totals, axis=0)

                    # 2. Medoid + MaxMin diverse selection (deterministic, feature-only, dedup=True)
                    entry = {
                        "rand_base": float(r_base),
                        "rand_blup": float(r_blup),
                        "rand_unsh": float(r_unsh),
                    }
                    valid_both = True
                    for mode in ("medoid_maxmin", "kennard_stone"):
                        loc_cal = select_diverse_indices(Z_s, k, mode=mode)
                        cal_mask = np.zeros(n, dtype=bool)
                        cal_mask[loc_cal] = True
                        ev_loc = np.flatnonzero(~cal_mask)
                        ev_loc = ev_loc[~np.isin(m_s[ev_loc], m_s[loc_cal])]
                        if len(ev_loc) == 0:
                            valid_both = False
                            break
                        b = float(e_s[loc_cal].mean())
                        err = e_s[ev_loc]
                        entry[f"{mode}_base"] = float(np.mean(err ** 2))
                        entry[f"{mode}_blup"] = float(np.mean((err - lam * b) ** 2))
                        entry[f"{mode}_unsh"] = float(np.mean((err - b) ** 2))

                        # Also compute strictly common-evaluation comparison: evaluate BOTH random draws
                        # (that don't overlap?) -- better yet, report relative MSE gain (1 - blup/base)
                        # AND full-study evaluation excluding union? No, report base_MSE & gain transparently!
                    if not valid_both:
                        continue
                    per_study.setdefault(grp_str, []).append(entry)

        # Average over repeats within study, then equally over studies (matching v6/v7 protocol)
        studies = sorted(per_study.keys())
        s_avg = {}
        for s in studies:
            recs = per_study[s]
            s_avg[s] = {m: float(np.mean([r[m] for r in recs])) for m in recs[0].keys()}

        # Study-equal aggregates & 2000 whole-study bootstrap intervals
        def arr(field):
            return np.array([s_avg[s][field] for s in studies], dtype=float)

        r_base_a = arr("rand_base")
        r_blup_a = arr("rand_blup")
        out = {
            "dataset": name,
            "k": k,
            "studies": len(studies),
            "random": {
                "base_MSE": float(r_base_a.mean()),
                "blup_MSE": float(r_blup_a.mean()),
                "base_RMSE": float(np.sqrt(r_base_a.mean())),
                "blup_RMSE": float(np.sqrt(r_blup_a.mean())),
                "gain_pct": float(100.0 * (1.0 - r_blup_a.mean() / r_base_a.mean())),
            },
        }
        rng = rng_boot(f"E2_{name}")
        B = 2000
        boot_idx = rng.integers(0, len(studies), size=(B, len(studies)))

        for mode in ("medoid_maxmin", "kennard_stone"):
            m_base_a = arr(f"{mode}_base")
            m_blup_a = arr(f"{mode}_blup")
            diff_blup = m_blup_a.mean() - r_blup_a.mean()
            diff_base = m_base_a.mean() - r_base_a.mean()
            gain_m = 1.0 - m_blup_a.mean() / m_base_a.mean()
            gain_r = 1.0 - r_blup_a.mean() / r_base_a.mean()
            diff_gain_pp = 100.0 * (gain_m - gain_r)

            b_diff_blup = m_blup_a[boot_idx].mean(axis=1) - r_blup_a[boot_idx].mean(axis=1)
            b_gain_m = 1.0 - m_blup_a[boot_idx].mean(axis=1) / m_base_a[boot_idx].mean(axis=1)
            b_gain_r = 1.0 - r_blup_a[boot_idx].mean(axis=1) / r_base_a[boot_idx].mean(axis=1)
            b_diff_gain_pp = 100.0 * (b_gain_m - b_gain_r)

            out[mode] = {
                "base_MSE": float(m_base_a.mean()),
                "blup_MSE": float(m_blup_a.mean()),
                "base_RMSE": float(np.sqrt(m_base_a.mean())),
                "blup_RMSE": float(np.sqrt(m_blup_a.mean())),
                "gain_pct": float(100.0 * gain_m),
                "diff_blup_MSE_vs_random": float(diff_blup),
                "diff_blup_MSE_CI95": [
                    float(np.percentile(b_diff_blup, 2.5)),
                    float(np.percentile(b_diff_blup, 97.5)),
                ],
                "diff_base_MSE_vs_random": float(diff_base),
                "diff_gain_pp_vs_random": float(diff_gain_pp),
                "diff_gain_pp_CI95": [
                    float(np.percentile(b_diff_gain_pp, 2.5)),
                    float(np.percentile(b_diff_gain_pp, 97.5)),
                ],
            }
        results[name] = out
        mm = out["medoid_maxmin"]
        ks = out["kennard_stone"]
        rd = out["random"]
        print(
            f"[E2] {name:8s} (S={len(studies):3d}): "
            f"Rand BLUP={rd['blup_MSE']:.2f} (base {rd['base_MSE']:.2f}, gain {rd['gain_pct']:.1f}%) | "
            f"Medoid-MaxMin BLUP={mm['blup_MSE']:.2f} (base {mm['base_MSE']:.2f}, gain {mm['gain_pct']:.1f}%, "
            f"dMSE={mm['diff_blup_MSE_vs_random']:+.2f} {mm['diff_blup_MSE_CI95'][0]:+.2f}..{mm['diff_blup_MSE_CI95'][1]:+.2f}) | "
            f"KS BLUP={ks['blup_MSE']:.2f} (base {ks['base_MSE']:.2f}, gain {ks['gain_pct']:.1f}%)",
            flush=True,
        )
    return results


def main():
    datasets = {name: load_corpus(name) for name in PRIMARY}
    e3 = run_e3_fingerprints(datasets)
    e2 = run_e2_diverse_calibration(datasets)

    # Verify E2 random baseline reproduces v6 C1_C2_summary.csv closely
    v6_c1 = read_csv_rows(V6 / "results/C1_C2_summary.csv")
    parity = {}
    for row in v6_c1:
        if row["dataset"] in PRIMARY and row["family"] == "HGB" and row["k"] == "3" and row["dedup"] == "True":
            ds = row["dataset"]
            parity[ds] = {
                "v6_studies": int(row["studies"]),
                "e2_studies": e2[ds]["studies"],
                "v6_blup_MSE": float(row["BLUP_MSE"]),
                "e2_rand_blup_MSE": e2[ds]["random"]["blup_MSE"],
                "abs_diff": abs(float(row["BLUP_MSE"]) - e2[ds]["random"]["blup_MSE"]),
            }
    print("[E2 parity check vs v6 C1_C2_summary.csv]:", json.dumps(parity, indent=2), flush=True)

    payload = {
        "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "scope": "Isolated post-v8 exploratory extensions (E3: 4-corpus 20-repeat feature-space fingerprint; E2: diverse-mix k=3 selection on cached v5 HGB study-disjoint predictions). v4-v8 outputs untouched.",
        "E3_fingerprints": e3,
        "E2_diverse_calibration": e2,
        "E2_v6_parity_check": parity,
    }
    (OUT / "extensions_v9_summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("Saved:", OUT / "extensions_v9_summary.json", flush=True)


if __name__ == "__main__":
    main()
