"""Shared Gaussian-copula measures and animal-weighted evaluation.

Gaussian-copula O-information computed in closed form from correlation matrices:
    log|R_{-j}| = log|R| + log (R^{-1})_{jj}
    Omega = 1/2 [ (n-2) log|R| - sum_j log|R_{-j}| ] = -log|R| - 1/2 sum_j log (R^{-1})_{jj}
    TC    = -1/2 log|R|,     DTC = TC - Omega
Units: nats (Camilo values = these values). AUCs are unit-free.
"""
from math import comb
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
OUT = ROOT / "results" / "02_widespread_signatures"

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LN2 = np.log(2.0)

R_STATES = {"MA": ("MA_awake",), "DBS": ("DBS_awake",)}
NR_STATES = {"MA": ("moderate_propofol", "deep_propofol", "ketamine", "ts_selv2", "ts_selv4"),
             "DBS": ("ts_off", "ts_on_3V_control", "ts_on_5V_control")}
NR_DEEP = {"MA": ("deep_propofol", "ketamine", "ts_selv4"), "DBS": NR_STATES["DBS"]}
PRETTY = {"MA_awake": "Awake", "ts_selv2": "Sevo light", "ts_selv4": "Sevo deep",
          "moderate_propofol": "Propofol light", "deep_propofol": "Propofol deep", "ketamine": "Ketamine",
          "DBS_awake": "Awake", "ts_on_5V": "CT high (5V)", "ts_on_3V": "CT low (3V)",
          "ts_on_5V_control": "VT high", "ts_on_3V_control": "VT low", "ts_off": "DBS off"}


def load(dataset, cov_file="covariance_matrices_gc.h5", gsr=False):
    """Return correlation matrices (S,82,82) and metadata for every state of a dataset."""
    meta = pd.read_csv(DATA / "scan_metadata.csv", dtype={"animal": "string"})
    meta.loc[(meta.dataset == "MA") & (meta.animal == "L"), "animal"] = "Ki"
    mats, rows = [], []
    with h5py.File(ROOT / "results" / "00_data_preparation" / "R0_A_preprocessing" / cov_file) as f:
        for state in f[dataset]:
            c = f[dataset][state][:].astype(np.float64)
            r = meta[(meta.dataset == dataset) & (meta.state == state)].sort_values("scan_index")
            assert np.array_equal(r.scan_index.to_numpy(), np.arange(len(c))), (dataset, state)
            mats.append(c); rows.append(r)
    C = np.concatenate(mats)
    if gsr:
        C = regress_global(C)
    sd = np.sqrt(np.diagonal(C, axis1=1, axis2=2))
    Rm = C / (sd[:, :, None] * sd[:, None, :])
    return Rm, pd.concat(rows, ignore_index=True)


def regress_global(C):
    """Exact covariance after regressing the ROI-mean signal g = w'x (w = 1/N) out of every ROI:
    Sigma_res = Sigma - (Sigma w)(Sigma w)' / (w' Sigma w)."""
    w = np.full(C.shape[1], 1.0 / C.shape[1])
    s = C @ w
    return C - s[:, :, None] * s[:, None, :] / np.einsum("i,sij,j->s", w, C, w)[:, None, None]


def labels(meta, dataset, nr_states=None):
    """class column: 'R', 'NR' or 'held' (any state outside R/NR)."""
    nr = nr_states or NR_STATES[dataset]
    return np.where(meta.state.isin(R_STATES[dataset]), "R", np.where(meta.state.isin(nr), "NR", "held"))


def animal_weights(meta, cls):
    """Equal total weight per animal within each class (Camilo's convention)."""
    m = pd.DataFrame({"cls": cls, "animal": meta.animal.to_numpy()})
    cnt = m.groupby(["cls", "animal"]).animal.transform("size")
    nan = m.groupby("cls").animal.transform("nunique")
    return (1.0 / (cnt * nan)).to_numpy(float)


# ---------- n-plet enumeration ----------
def all_nplets(n, n_regions=82):
    from itertools import combinations
    return np.array(list(combinations(range(n_regions), n)), dtype=np.int16)


def sample_nplets(n, k, seed, n_regions=82):
    rng = np.random.default_rng(seed)
    out = np.argsort(rng.random((int(k * 1.02) + 100, n_regions)), axis=1)[:, :n]
    out = np.unique(np.sort(out, axis=1), axis=0)
    rng.shuffle(out)
    return out[:k].astype(np.int16)


def nplets_for_order(n, k_sample=1_000_000, seed=2026):
    return all_nplets(n) if comb(82, n) <= 2_000_000 else sample_nplets(n, k_sample, seed + n)


# ---------- measures ----------
@torch.no_grad()
def measures(Rm, nplets, batch=None, want=("omega", "tc", "fc")):
    """Per-scan measures for every n-plet. Returns dict of float32 arrays (n_nplets, S).
    omega/tc in nats (matches Camilo/THOI output); fc = mean Fisher-z of within-n-plet correlations."""
    S, n = Rm.shape[0], nplets.shape[1]
    batch = batch or max(256, int(2.5e8 // (S * n * n * 8)))
    R = torch.as_tensor(Rm, dtype=torch.float64, device=DEV)
    iu = torch.triu_indices(n, n, 1, device=DEV)
    res = {k: np.empty((len(nplets), S), np.float32) for k in want}
    for a in range(0, len(nplets), batch):
        idx = torch.as_tensor(nplets[a:a + batch].astype(np.int64), device=DEV)
        sub = R[:, idx[:, :, None], idx[:, None, :]]                      # S,B,n,n
        if "omega" in want or "tc" in want:
            L = torch.linalg.cholesky(sub)
            logdet = 2 * torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1)
            P = torch.cholesky_inverse(L)
            lp = torch.log(torch.diagonal(P, dim1=-2, dim2=-1)).sum(-1)
            if "omega" in want:
                res["omega"][a:a + batch] = (-logdet - 0.5 * lp).T.cpu().numpy()
            if "tc" in want:
                res["tc"][a:a + batch] = (-0.5 * logdet).T.cpu().numpy()
        if "fc" in want:
            z = torch.atanh(sub[..., iu[0], iu[1]].clamp(-0.999999, 0.999999))
            res["fc"][a:a + batch] = z.mean(-1).T.cpu().numpy()
    return res


@torch.no_grad()
def weighted_auc(X, y, w, batch=20000):
    """Animal-weighted ROC-AUC (R=positive, higher score -> R) for each row of X (rows x scans).
    Equivalent to sklearn roc_auc_score(y, x, sample_weight=w)."""
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    wp = torch.as_tensor(w[pos], device=DEV, dtype=torch.float64)
    wn = torch.as_tensor(w[neg], device=DEV, dtype=torch.float64)
    W = wp[:, None] * wn[None, :]
    W = (W / W.sum()).to(torch.float32)
    out = np.empty(len(X))
    for a in range(0, len(X), batch):
        x = torch.as_tensor(X[a:a + batch], device=DEV)
        d = x[:, pos, None] - x[:, None, neg]
        out[a:a + batch] = ((d > 0).float() + 0.5 * (d == 0).float()).mul(W).sum((1, 2)).cpu().numpy()
    return out


