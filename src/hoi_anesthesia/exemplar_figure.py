from types import SimpleNamespace
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from .article_measures import animal_weights, labels, load, measures, weighted_auc
from .coupling import panel_letter
from .surface_maps import render
COND = {
    "MA_awake": dict(c='#191919', label="Awake", light=False),
    "ts_selv2": dict(c="#008a17", label="Sevo light", light=True),
    "ts_selv4": dict(c="#008a17", label="Sevo deep", light=False),
    "moderate_propofol": dict(c="#6a4ce2", label="Propofol light", light=True),
    "deep_propofol": dict(c="#6a4ce2", label="Propofol deep", light=False),
    "ketamine": dict(c="#f2a600", label="Ketamine", light=False),
    "DBS_awake": dict(c='#191919', label="Awake", light=False),
    "ts_off": dict(c="#6a4ce2", label="Off (propofol)", light=False),
    "ts_on_3V_control": dict(c="#00b894", label="VL low", light=True),
    "ts_on_5V_control": dict(c="#00b894", label="VL high", light=False),
    "ts_on_3V": dict(c="#f2a600", label="CT low", light=True),
    "ts_on_5V": dict(c="#ec4647", label="CT high", light=False),
}

ORDER = {'MA': ['MA_awake', 'ts_selv2', 'ts_selv4', 'moderate_propofol', 'deep_propofol', 'ketamine'], 'DBS': ['DBS_awake', 'ts_off', 'ts_on_3V_control', 'ts_on_5V_control', 'ts_on_3V', 'ts_on_5V']}
F = SimpleNamespace(FULL_W=7.5, INK='#191919', INK2='#666666', GRID='#d9d9d9', ORDER=ORDER, COND=COND, panel_letter=panel_letter, render=render)
ANIMAL_MK = {'A':'o', 'J':'s', 'K':'^', 'Ki':'D', 'R':'v', 'B':'o', 'Y':'^', 'N':'D', 'T':'v'}
POL_TXT = {'R_higher': 'higher in awake', 'R_lower': 'lower in awake'}

def omega_scan(ds, regions):
    Rm, meta = load(ds)
    return measures(Rm, np.array([regions], np.int16), want=('omega',))['omega'][0], meta

def wmedian(x, w):
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return x[o][np.searchsorted(c, c[-1] / 2)]

def violin_panel(ax, ds, regions, show_ylabel=True, held=("ts_on_3V", "ts_on_5V")):
    om, meta = omega_scan(ds, regions)
    order = F.ORDER[ds]
    pos = np.arange(len(order))
    for p, st in zip(pos, order):
        x = om[(meta.state == st).to_numpy()]
        cfg = F.COND[st]
        vp = ax.violinplot(x, [p], widths=0.8, showextrema=False)
        for b in vp["bodies"]:
            face = "#7f7f7f" if st.endswith("awake") else cfg["c"]
            b.set_facecolor(face)
            b.set_edgecolor(cfg["c"] if not st.endswith("awake") else F.INK)
            b.set_alpha(0.35 if cfg["light"] else 0.75)
            b.set_linewidth(1.0)
            if st in held:
                b.set_linestyle((0, (2, 1.5)))
        q1, med, q3 = np.percentile(x, [25, 50, 75])
        ax.plot([p, p], [q1, q3], color=F.INK, lw=2.2, solid_capstyle="butt", zorder=3)
        ax.plot(p, med, "o", ms=3.5, mfc="white", mec=F.INK, mew=0.8, zorder=4)
    # per-animal medians, connected to the same animal's awake median
    awake = order[0]
    for an in sorted(meta.animal.unique()):
        pts = []
        for p, st in zip(pos, order):
            m = (meta.state == st).to_numpy() & (meta.animal == an).to_numpy()
            if m.any():
                pts.append((p, np.median(om[m]), st))
        if not pts:
            continue
        aw = [q for q in pts if q[2] == awake]
        if aw:
            for q in pts:
                if q[2] != awake:
                    ax.plot([aw[0][0] + 0.18, q[0] + 0.18], [aw[0][1], q[1]], color=F.INK2, lw=0.5, alpha=0.6, zorder=2)
        for q in pts:
            ax.plot(q[0] + 0.18, q[1], ANIMAL_MK[an], ms=4, mfc="white", mec=F.INK, mew=0.8, zorder=5)
    ax.axhline(0, color=F.INK2, lw=0.8, ls=(0, (3, 3)), zorder=1)
    ax.set_xticks(pos, [F.COND[s]["label"] for s in order], rotation=35, ha="right")
    ax.set_xlim(-0.6, len(order) - 0.4)
    ax.grid(axis="x", visible=False)
    if show_ylabel:
        ax.set_ylabel("O-information Ω (nats)")
    cls = labels(meta, ds)
    k = cls != "held"
    y = (cls[k] == "R").astype(int)
    w = animal_weights(meta[k], cls[k])
    auc = weighted_auc(om[None, k].astype(np.float32), y, w)[0]
    mR, mN = wmedian(om[k][y == 1], w[y == 1]), wmedian(om[k][y == 0], w[y == 0])
    return auc, mR, mN

def brain_strip(fig, spec, values, vmax, cmap, outline):
    views = ["L_lat", "L_med", "dorsal", "R_med", "R_lat"]
    gs = GridSpecFromSubplotSpec(1, 5, subplot_spec=spec, wspace=0.02, width_ratios=[1.2, 1.2, 0.85, 1.2, 1.2])
    axes = []
    for i, vw in enumerate(views):
        ax = fig.add_subplot(gs[0, i])
        F.render(ax, values, vw, vmin=0, vmax=vmax, cmap=cmap, outline=outline)
        axes.append(ax)
    axes[0].text(0.5, -0.08, "Left lateral", transform=axes[0].transAxes, ha="center", va="top", fontsize=6.5, color=F.INK2)
    axes[4].text(0.5, -0.08, "Right lateral", transform=axes[4].transAxes, ha="center", va="top", fontsize=6.5, color=F.INK2)
    return axes

def animal_legend(fig, y):
    kw = dict(ncol=5, title_fontsize=7.5, alignment="left", columnspacing=0.9, handletextpad=0.25, borderaxespad=0)
    h = [Line2D([], [], ls="none", marker=ANIMAL_MK[a], mfc="white", mec=F.INK, label=a) for a in ["A", "J", "K", "Ki", "R"]]
    h2 = [Line2D([], [], ls="none", marker=ANIMAL_MK[a], mfc="white", mec=F.INK, label=a) for a in ["B", "J", "Y", "N", "T"]]
    fig.legend(handles=h, loc="lower left", bbox_to_anchor=(0.08, y), title="Per-animal medians, multi-anaesthesia monkeys", **kw)
    fig.legend(handles=h2, loc="lower left", bbox_to_anchor=(0.56, y), title="DBS monkeys", **kw)

def plot_exemplars(exemplars, maps):
    EXEMPLARS = {'auc': exemplars}
    fig = plt.figure(figsize=(F.FULL_W, 8.7))
    outer = GridSpec(4, 2, figure=fig, height_ratios=[2.0, 0.95, 2.0, 0.95], hspace=0.5, wspace=0.18)
    vmax = float(np.ceil(max(m.max() for m in maps.values())))
    letters = iter("ABCD")
    info = {}
    for r, ds in enumerate(("MA", "DBS")):
        for c, pol in enumerate(("R_higher", "R_lower")):
            n, reg = EXEMPLARS["auc"][(ds, pol)]
            ax = fig.add_subplot(outer[2 * r, c])
            auc, mR, mN = violin_panel(ax, ds, reg, show_ylabel=(c == 0))
            a_pol = auc if pol == "R_higher" else 1 - auc
            ax.set_title(f"{'Multi-anaesthesia' if ds == 'MA' else 'DBS'}: {POL_TXT[pol]} (n = {n})")
            yb, va = (0.97, "top") if pol == "R_higher" else (0.03, "bottom")
            ax.text(0.98, yb, f"in-sample AUC {a_pol:.2f}\nmedian Ω: awake {mR:+.2f}, non-resp. {mN:+.2f}",
                    transform=ax.transAxes, ha="right", va=va, fontsize=7,
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=F.GRID, lw=0.6))
            F.panel_letter(ax, next(letters), x=-0.16 if c == 0 else -0.08)
            brain_strip(fig, outer[2 * r + 1, c], maps[(ds, pol)], vmax, "Blues" if pol == "R_higher" else "Reds", reg)
            info[(ds, pol)] = (n, reg, a_pol, mR, mN)
    # colorbars, one under each column (blue: Ω higher in awake; red: Ω lower in awake)
    for i, cmap in enumerate(("Blues", "Reds")):
        cax = fig.add_axes([0.14 + 0.47 * i, 0.112, 0.33, 0.009])
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, vmax), cmap=cmap), cax=cax, orientation="horizontal")
        cb.set_label("Regional enrichment among top-1% sets (1 = expected)", fontsize=7)
        cb.ax.axvline(1, color=F.INK, lw=1)
        cb.ax.tick_params(labelsize=7)
    animal_legend(fig, 0.0)
    fig.subplots_adjust(bottom=0.155, top=0.97, left=0.08, right=0.99)
    return fig, info

