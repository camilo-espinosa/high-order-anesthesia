from pathlib import Path
import matplotlib as mpl
from matplotlib.collections import PolyCollection
import nibabel as nib
import numpy as np

VIS = Path(__file__).resolve().parents[2] / 'data' / 'visualization'
INK = '#191919'
_SURF = None

VIEWS = {
    'L_lat': dict(d=(1, 0, 0), up=(0, 0, 1), hemi=1, mirror=True),
    'L_med': dict(d=(-1, 0, 0), up=(0, 0, 1), hemi=1, mirror=True),
    'R_lat': dict(d=(-1, 0, 0), up=(0, 0, 1), hemi=2, mirror=True),
    'R_med': dict(d=(1, 0, 0), up=(0, 0, 1), hemi=2, mirror=True),
    'dorsal': dict(d=(0, 0, 1), up=(0, 1, 0), hemi=0, mirror=True),
}

def _surface():
    global _SURF
    if _SURF is None:
        s = nib.load(VIS / "f99_surface_147k.gii")
        arrs = [d.data for d in s.darrays]
        v = next(a for a in arrs if np.issubdtype(a.dtype, np.floating)).astype(float)
        f = next(a for a in arrs if np.issubdtype(a.dtype, np.integer)).astype(int)
        lab = nib.load(VIS / "f99_regionMapping_147k_84.gii").darrays[0].data.astype(int)
        # ROI index (0-81) -> label: 0-40 -> 0-40, 41-81 -> 42-82
        roi = np.full(lab.shape, -1)
        roi[(lab >= 0) & (lab <= 40)] = lab[(lab >= 0) & (lab <= 40)]
        roi[(lab >= 42) & (lab <= 82)] = lab[(lab >= 42) & (lab <= 82)] - 1
        _SURF = (v, f, roi)
    return _SURF


def render(ax, values, view, vmin=0, vmax=3, cmap="Blues", outline=None, nan_color="#e6e6e6", flip=False):
    """values: (82,) per ROI; outline: ROI indices whose borders are drawn in black."""
    from matplotlib.collections import LineCollection
    v, f, roi = _surface()
    cfg = VIEWS[view]
    d = np.array(cfg["d"], float); up = np.array(cfg["up"], float)
    right = np.cross(-d, up)          # forward = -d
    xmid = v[:, 0].mean()
    keepv = np.ones(len(v), bool)
    if cfg["hemi"] == 1:
        keepv = v[:, 0] >= xmid
    elif cfg["hemi"] == 2:
        keepv = v[:, 0] < xmid
    fk = f[keepv[f].all(1)]
    P = np.c_[v @ right, v @ up]
    if cfg.get("mirror"):
        P[:, 0] = -P[:, 0]
    depth = v @ d
    tri = v[fk]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    if flip:
        n = -n
    nd = n @ d
    vis = nd > 0
    fk, nd = fk[vis], nd[vis]
    order = np.argsort(depth[fk].mean(1))
    fk, nd = fk[order], nd[order]
    cm = mpl.colormaps[cmap] if isinstance(cmap, str) else cmap
    norm = mpl.colors.Normalize(vmin, vmax)
    froi = roi[fk[:, 0]]
    col = np.tile(mpl.colors.to_rgba(nan_color), (len(fk), 1))
    ok = froi >= 0
    col[ok] = cm(norm(np.clip(np.asarray(values, float)[froi[ok]], vmin, vmax)))
    col[:, :3] *= np.clip(0.45 + 0.55 * nd, 0.35, 1.0)[:, None]
    ax.add_collection(PolyCollection(P[fk], facecolors=col, edgecolors="none", antialiased=False))
    if outline is not None:
        sel = np.isin(roi, list(outline))
        e = np.concatenate([fk[:, [0, 1]], fk[:, [1, 2]], fk[:, [2, 0]]])
        e = e[sel[e[:, 0]] != sel[e[:, 1]]]
        ax.add_collection(LineCollection(P[e], colors=INK, linewidths=0.7))
    pts = P[np.unique(fk)]
    ax.set_xlim(pts[:, 0].min(), pts[:, 0].max())
    ax.set_ylim(pts[:, 1].min(), pts[:, 1].max())
    ax.set_aspect("equal")
    ax.axis("off")
