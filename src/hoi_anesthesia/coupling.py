"""Calculations for coupling-magnitude analyses."""

import numpy as np


def residualise(y, x):
    xc = x - x.mean(1, keepdims=True)
    yc = y - y.mean(1, keepdims=True)
    b = (xc * yc).sum(1, keepdims=True) / (xc * xc).sum(1, keepdims=True)
    return yc - b * xc


def poly_res(y, X):
    out = np.empty_like(y)
    for i in range(len(y)):
        design = np.column_stack([np.ones(y.shape[1])] + X(i))
        out[i] = y[i] - design @ np.linalg.lstsq(design, y[i], rcond=None)[0]
    return out


def corr3(a, b, c):
    return np.array([[1, a, b], [a, 1, c], [b, c, 1.0]])


def omega_np(R):
    n = R.shape[0]
    ld = np.linalg.slogdet(R)[1]
    minors = sum(np.linalg.slogdet(np.delete(np.delete(R, j, 0), j, 1))[1] for j in range(n))
    return 0.5 * ((n - 2) * ld - minors)


def chance(ax, y=0.5):
    ax.axhline(y, color="#666666", ls=(0, (3, 3)), lw=0.8, zorder=0)


def panel_letter(ax, letter, x=-0.12, y=1.06):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=12, fontweight="bold", va="bottom", ha="left")
