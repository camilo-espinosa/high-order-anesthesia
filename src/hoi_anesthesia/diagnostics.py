"""Helpers for the preprocessing diagnostics (01_A) and O-information sensitivity (01_B) notebooks.

Time series follow the THOI convention: one scan is an array of shape (T, N)
(time points x regions); a state is an array of shape (n_scans, T, N).
"""

from __future__ import annotations

import itertools

import numpy as np
from scipy.io import loadmat

TR_SECONDS = {"MA": 2.4, "DBS": 1.25}

# State name used in the analysis -> variable name inside the MATLAB files.
# Dictionary order is the plotting order used in the figure notebooks.
MAT_KEYS = {
    "MA": {
        "MA_awake": "ts_aw",
        "ts_selv2": "ts_selv2",
        "ts_selv4": "ts_selv4",
        "moderate_propofol": "ts_lpp",
        "deep_propofol": "ts_dpp",
        "ketamine": "ts_keta",
    },
    "DBS": {
        "DBS_awake": "ts_aw",
        "ts_on_5V": "ts_on_5V",
        "ts_on_3V": "ts_on_3V",
        "ts_on_5V_control": "ts_on_5V_control",
        "ts_on_3V_control": "ts_on_3V_control",
        "ts_off": "ts_off",
    },
}

PRETTY_LABELS = {
    "MA_awake": "Awake",
    "ts_selv2": "2% Sevo",
    "ts_selv4": "4% Sevo",
    "deep_propofol": "Deep Ppfl",
    "moderate_propofol": "Moderate Ppfl",
    "ketamine": "Ketamine",
    "DBS_awake": "Awake",
    "ts_on_5V": "CT high",
    "ts_off": "off",
    "ts_on_3V_control": "VT low",
    "ts_on_5V_control": "VT high",
    "ts_on_3V": "CT low",
}

CLASS_COLORS = {"C": "#FF9900", "NR": "#9C7AD8", "descriptive": "#9E9E9E"}

MATCHED_LENGTH = 250


# --------------------------------------------------------------------------- #
# Loading and bookkeeping
# --------------------------------------------------------------------------- #
def load_timeseries(mat_path, dataset):
    """Return {state: array (n_scans, T, N)} in the analysis state order."""
    mat = loadmat(str(mat_path))
    return {
        state: np.stack([np.asarray(cell, dtype=np.float64).T for cell in mat[key].flat])
        for state, key in MAT_KEYS[dataset].items()
    }






def to_builtin(obj):
    """Recursively convert NumPy scalars/arrays so the object is JSON serialisable."""
    if isinstance(obj, dict):
        return {str(k): to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_builtin(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_builtin(obj.tolist())
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        value = float(obj)
        return None if np.isnan(value) else value
    if isinstance(obj, float) and np.isnan(obj):
        return None
    return obj


# --------------------------------------------------------------------------- #
# Covariance / correlation utilities
# --------------------------------------------------------------------------- #




def upper(mat):
    iu = np.triu_indices(mat.shape[-1], 1)
    return mat[..., iu[0], iu[1]]




# --------------------------------------------------------------------------- #
# Global signal
# --------------------------------------------------------------------------- #
def zscore_regions(x):
    x = x - x.mean(axis=0)
    return x / x.std(axis=0)


def global_signal(x, standardize=True):
    """Mean regional signal. Regions are z-scored first so that arbitrary
    per-region scaling (which the Gaussian copula ignores) does not set the weights."""
    z = zscore_regions(x) if standardize else x - x.mean(axis=0)
    return z.mean(axis=1)








# --------------------------------------------------------------------------- #
# Spectra
# --------------------------------------------------------------------------- #












# --------------------------------------------------------------------------- #
# Temporal properties and harmonisation
# --------------------------------------------------------------------------- #












# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #








# --------------------------------------------------------------------------- #
# O-information
# --------------------------------------------------------------------------- #
def sample_nplets(n_regions, order, n_samples, rng):
    """Unique sorted n-plets sampled uniformly at random, shape (n_samples, order)."""
    total = 1
    for i in range(order):
        total = total * (n_regions - i) // (i + 1)
    if n_samples >= total:
        return np.array(list(itertools.combinations(range(n_regions), order)))
    seen, out = set(), []
    while len(out) < n_samples:
        cand = tuple(sorted(rng.choice(n_regions, size=order, replace=False).tolist()))
        if cand not in seen:
            seen.add(cand)
            out.append(cand)
    return np.array(out)










