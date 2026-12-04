from types import SimpleNamespace
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from .article_measures import load as data
from .coupling import omega_np, panel_letter
from .surface_maps import render

INK = '#191919'
COND = {
    "MA_awake": dict(c=INK, label="Awake", light=False),
    "ts_selv2": dict(c="#008a17", label="Sevo light", light=True),
    "ts_selv4": dict(c="#008a17", label="Sevo deep", light=False),
    "moderate_propofol": dict(c="#6a4ce2", label="Propofol light", light=True),
    "deep_propofol": dict(c="#6a4ce2", label="Propofol deep", light=False),
    "ketamine": dict(c="#f2a600", label="Ketamine", light=False),
    "DBS_awake": dict(c=INK, label="Awake", light=False),
    "ts_off": dict(c="#6a4ce2", label="Off (propofol)", light=False),
    "ts_on_3V_control": dict(c="#00b894", label="VL low", light=True),
    "ts_on_5V_control": dict(c="#00b894", label="VL high", light=False),
    "ts_on_3V": dict(c="#f2a600", label="CT low", light=True),
    "ts_on_5V": dict(c="#ec4647", label="CT high", light=False),
}

F = SimpleNamespace(COND=COND, FULL_W=7.5, GRID='#d9d9d9', INK='#191919', INK2='#666666', panel_letter=panel_letter, render=render)

def plot_study_design(regions):
    EXEMPLARS = {'auc': {('MA', 'R_lower'): (len(regions), regions)}}
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    fig = plt.figure(figsize=(F.FULL_W, 7.6))
    gs = GridSpec(3, 1, figure=fig, height_ratios=[1.3, 1.25, 1.25], hspace=0.22)

    def box(ax, x, y, w, h, fc, ec=None, lw=1.0, alpha=1.0, ls="-", r=0.015):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec or fc,
                                    lw=lw, alpha=alpha, ls=ls, transform=ax.transAxes, clip_on=False))

    def arrow(ax, p0, p1, c=F.INK2):
        ax.add_patch(FancyArrowPatch(p0, p1, transform=ax.transAxes, arrowstyle="-|>", mutation_scale=10, color=c, lw=1.1))

    # ---------------- A: datasets and macrostates
    ax = fig.add_subplot(gs[0]); ax.axis("off"); F.panel_letter(ax, "A", x=-0.02, y=0.98)
    ax.text(0.03, 1.0, "Datasets and macrostates", fontweight="bold", fontsize=9.5, transform=ax.transAxes, va="top")
    rows = [("Multi-anaesthesia (MA)\n5 macaques, TR 2.4 s", 0.58,
             [("MA_awake", "24 runs\nA, J, K", "awake"), ("ts_selv2", "18 · J, Ki, R", "level 3"),
              ("ts_selv4", "11 · Ki, R", "level 4"), ("moderate_propofol", "21 · J, K, R", "level 3"),
              ("deep_propofol", "23 · J, K, R", "level 4"), ("ketamine", "22 · K, Ki, R", "level 4")]),
            ("DBS (propofol)\n5 macaques, TR 1.25 s", 0.16,
             [("DBS_awake", "36 runs\nB, J, Y", "arousal 11/11"), ("ts_off", "28 · N, T", "0/11"),
              ("ts_on_3V_control", "18 · T", "0/11"), ("ts_on_5V_control", "18 · T", "0/11"),
              ("ts_on_3V", "31 · N, T", "3/11"), ("ts_on_5V", "25 · N, T", "9/11")])]
    x0, w, gap = 0.22, 0.118, 0.012
    for label, y, conds in rows:
        ax.text(0.0, y + 0.14, label, fontsize=7.6, va="center", transform=ax.transAxes)
        for k, (st, n_txt, beh) in enumerate(conds):
            cfg = F.COND[st]
            x = x0 + k * (w + gap) + (0.02 if k > 0 else 0)
            held = st in ("ts_on_3V", "ts_on_5V")
            fc = "#7f7f7f" if st.endswith("awake") else cfg["c"]
            box(ax, x, y, w, 0.3, fc, ec=F.INK if held else fc, alpha=0.35 if cfg["light"] else 0.8, lw=1.2,
                ls="--" if held else "-")
            ax.text(x + w / 2, y + 0.21, cfg["label"], ha="center", va="center", fontsize=7, fontweight="bold",
                    color="white" if (not cfg["light"] and st != "ketamine" and not held) else F.INK, transform=ax.transAxes)
            ax.text(x + w / 2, y + 0.085, f"{n_txt}\n{beh}", ha="center", va="center", fontsize=6,
                    color="white" if (not cfg["light"] and st != "ketamine" and not held) else F.INK, transform=ax.transAxes)
    # in-box macrostate tags and key
    for label, y, conds in rows:
        for k, (st, _, _) in enumerate(conds):
            x = x0 + k * (w + gap) + (0.02 if k > 0 else 0)
            tag = "R" if st.endswith("awake") else ("held out" if st in ("ts_on_3V", "ts_on_5V") else "NR")
            ax.text(x + w - 0.006, y + 0.285, tag, ha="right", va="top", fontsize=5.8, fontweight="bold",
                    color="white" if tag == "R" else F.INK, transform=ax.transAxes)
    ax.text(0.5, 0.02, "R: responsive (awake) · NR: non-responsive (anaesthesia, VL control stimulation) · "
            "held out (dashed): never used for selection or fitting", ha="center", va="center", fontsize=6.6,
            color=F.INK2, transform=ax.transAxes)
    # ---------------- B: what is computed
    sub = GridSpecFromSubplotSpec(1, 4, subplot_spec=gs[1], width_ratios=[1.0, 1.15, 0.75, 1.5], wspace=0.35)
    reg = EXEMPLARS["auc"][("MA", "R_lower")][1]
    axb = fig.add_subplot(sub[0, 0])
    F.render(axb, np.where(np.isin(np.arange(82), reg), 2.5, 0.4), "dorsal", vmin=0, vmax=3, cmap="Reds", outline=reg)
    F.panel_letter(axb, "B", x=-0.3, y=1.02)
    axb.set_title("82 cortical regions;\nsets of n = 3–9 regions", fontsize=7.5, loc="center", fontweight="normal")
    Rm, meta = data("MA")
    ex = np.flatnonzero((meta.state == "MA_awake").to_numpy())[3]
    axt = fig.add_subplot(sub[0, 1])
    rng = np.random.default_rng(1)
    C = Rm[ex][np.ix_(reg, reg)]
    L = np.linalg.cholesky(C)
    ts = (L @ rng.standard_normal((len(reg), 160)))
    from scipy.ndimage import gaussian_filter1d
    ts = gaussian_filter1d(ts, 3, axis=1)
    for i in range(len(reg)):
        axt.plot(ts[i] / ts[i].std() * 0.35 + i, color="#ec4647", lw=0.8)
    axt.set(yticks=range(len(reg)), yticklabels=[f"ROI {r + 1}" for r in reg], xticks=[], title="Copula-normalised\nBOLD signals")
    axt.grid(False); axt.spines["left"].set_visible(False); axt.tick_params(axis="y", length=0, labelsize=6.5)
    axt.title.set_fontsize(7.5); axt.title.set_fontweight("normal"); axt.title.set_horizontalalignment("center")
    axm = fig.add_subplot(sub[0, 2])
    axm.imshow(C, vmin=-1, vmax=1, cmap="RdBu_r")
    for i in range(len(reg)):
        for j in range(len(reg)):
            axm.text(j, i, f"{C[i, j]:.2f}", ha="center", va="center", fontsize=5.5, color="white" if abs(C[i, j]) > 0.7 else F.INK)
    axm.set(xticks=[], yticks=[]); axm.grid(False)
    axm.set_title("Correlation\nmatrix R", fontsize=7.5, fontweight="normal", loc="center")
    axe = fig.add_subplot(sub[0, 3]); axe.axis("off")
    axe.text(0.0, 0.98, "O-information (Gaussian copula)", fontsize=8, fontweight="bold", va="top", transform=axe.transAxes)
    axe.text(0.0, 0.8, r"$\Omega=\mathrm{TC}-\mathrm{DTC}$", fontsize=9, va="top", transform=axe.transAxes)
    axe.text(0.0, 0.62, r"$\mathrm{TC}=-\frac{1}{2}\log|\mathbf{R}|$", fontsize=8, va="top", transform=axe.transAxes)
    axe.text(0.0, 0.42, "Ω > 0: redundancy-dominated\nΩ < 0: synergy-dominated\nΩ = 0 for any pair of regions",
             fontsize=7, va="top", transform=axe.transAxes)
    axe.text(0.0, 0.08, "Pairwise baselines: mean FC, single edges,\nregularised classifiers on edges",
             fontsize=6.8, va="bottom", color=F.INK2, transform=axe.transAxes)
    om = omega_np(C)
    axm.text(0.5, -0.12, f"Ω = {om:+.2f} nats", transform=axm.transAxes, ha="center", va="top", fontsize=7)

    # ---------------- C: analysis pipeline
    ax = fig.add_subplot(gs[2]); ax.axis("off"); F.panel_letter(ax, "C", x=-0.02, y=1.0)
    ax.text(0.02, 1.02, "Analysis pipeline", fontweight="bold", fontsize=9.5, transform=ax.transAxes, va="top")
    steps = [
        (0.0, 0.5, "1  Representative sets", "best set on all data;\nregional enrichment\n(descriptive)", "Fig 2"),
        (0.2, 0.5, "2  Selection-free", "all sets (n = 3, 4) or\n10⁶ random sets (n ≥ 5);\nAUC across sets", "Fig 3"),
        (0.4, 0.5, "3  Beyond pairwise", "Ω vs mean FC per set;\nΩ at matched coupling\nstrength", "Fig 4"),
        (0.6, 0.5, "4  Held-out animals", "select set and fit pairwise\nmodels on training animals;\ntest held-out animal×state", "Fig 5A–D"),
        (0.8, 0.5, "5  Stimulation, transfer", "CT vs same animal's\nanaesthesia; sets from\nother dataset", "Fig 5E,F;\nTables 1–2"),
    ]
    for (x, y, t1, t2, where) in steps:
        box(ax, x + 0.005, y - 0.08, 0.185, 0.5, "#f2f2f2", ec=F.GRID, lw=0.8)
        ax.text(x + 0.015, y + 0.37, t1, fontsize=6.9, fontweight="bold", va="top", transform=ax.transAxes)
        ax.text(x + 0.012, y + 0.24, t2, fontsize=6.2, va="top", transform=ax.transAxes)
        ax.text(x + 0.18, y - 0.05, where, fontsize=6.6, ha="right", va="bottom", color="#257de0", fontweight="bold", transform=ax.transAxes)
    for k in range(4):
        arrow(ax, (0.19 + 0.2 * k + 0.003, 0.67), (0.2 + 0.2 * k + 0.004, 0.67))
    ax.text(0.5, 0.2, "Inference: exact animal×condition block-permutation null (all relabellings) · animal-weighted ROC-AUC (chance 0.5)\n"
            "within-animal tests with the tested animal excluded from selection",
            ha="center", va="center", fontsize=6.7, transform=ax.transAxes,
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=F.GRID, lw=0.8))
    ax.text(0.5, 0.02, "Selection (training animals)  →  evaluation (held-out animals, held-out conditions)",
            ha="center", va="center", fontsize=7, style="italic", color=F.INK2, transform=ax.transAxes)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.97, bottom=0.03)
    return fig, dict(regions=np.asarray(reg), correlation=C, simulated_signal=ts, scan_index=ex, omega=om)
