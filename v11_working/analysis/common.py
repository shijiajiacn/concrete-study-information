"""Shared helpers for v11 supplementary analyses (read-only on v4-v10)."""
from pathlib import Path
import sys
import hashlib
import numpy as np

V11 = Path(__file__).resolve().parents[1]
BASE = V11.parent
V5 = BASE / "v5_delivery"
V6 = BASE / "v6_delivery"
V7 = BASE / "v7_delivery"
V10 = BASE / "v10_working"
OUT = V11 / "results"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(V10 / "code"))
from run_hgp_matched_v10 import load_corpus, mixtures, fit_transform_train_only, m_to_bin, PRIMARY, M_BINS  # noqa: E402,F401

Z95 = 1.959963984540054


def rng_of(s):
    return np.random.default_rng(int(hashlib.sha256(("v11|" + s).encode()).hexdigest()[:16], 16))


def matern(D, pars):
    tau0, tau1, ell = pars["tau0_sq"], pars["tau1_sq"], pars["ell"]
    if tau1 <= 0.0:
        return np.full(D.shape, tau0, dtype=float)
    sr3 = (np.sqrt(3.0) / ell) * D
    return tau0 + tau1 * (1.0 + sr3) * np.exp(-sr3)


def cluster_boot(mat_by_study, fn, key, B=2000):
    """mat_by_study: (S, p) per-study means; fn maps (S', p) mean vector -> scalar."""
    S = mat_by_study.shape[0]
    idx = rng_of("boot|" + key).integers(0, S, size=(B, S))
    vals = np.array([fn(mat_by_study[i].mean(axis=0)) for i in idx])
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]
