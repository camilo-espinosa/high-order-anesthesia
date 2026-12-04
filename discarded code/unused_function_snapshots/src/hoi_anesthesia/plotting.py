import torch
from thoi.measures.gaussian_copula import multi_order_measures, nplets_measures
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.cm as cm
import numpy as np
import pandas as pd
from collections import defaultdict
import h5py
import os
import itertools
from collections import Counter
from functools import lru_cache
import logging
import nibabel as nib
from nilearn import surface
import plotly.graph_objs as go
from plotly.subplots import make_subplots
from src.hoi_anesthesia.io import load_covariance_dict
from pathlib import Path
import plotly.io as pio

device = "cuda" if torch.cuda.is_available() else "cpu"


def plot_measures_accross_states(
    nplet: list,
    selected_measure: str = "O",
    title: str = "",
    custom_order: list = [
        "MA_awake",
        "ts_selv2",
        "ts_selv4",
        "moderate_propofol",
        "deep_propofol",
        "ketamine",
        "DBS_awake",
        "ts_on_5V",
        "ts_on_3V",
        "ts_on_5V_control",
        "ts_on_3V_control",
        "ts_off",
    ],
    font_size: float = 14,
    gc_path: str = "data/covariance_matrices_gc.h5",
    num: int = 0,
):

    # Example usage
    all_covs = load_covariance_dict(gc_path)

    O_list = []

    # con state_dict tenemos las npletas y su puntaje
    # Después hay que calcular las métricas para cada sujeto y estado:
    for dataset_name, dataset in all_covs.items():
        for state_name, state in dataset.items():
            for subject in range(state.shape[0]):
                measures_ = nplets_measures(
                    state[subject], [nplet], covmat_precomputed=True, device=device
                )
                measures = measures_[0, 0].cpu().numpy()

                O_list.append(
                    [
                        dataset_name,
                        state_name,
                        subject,
                        measures[0],
                        measures[1],
                        measures[2],
                        measures[3],
                        nplet,
                    ]
                )

    cols = ["Dataset", "State", "Subject", "TC", "DTC", "O", "S", "nplet"]
    O_df = pd.DataFrame(O_list, columns=cols)

    plt.rcParams.update({"font.size": font_size})

    nplet_sample = O_df
    nplet = nplet_sample.iloc[0]["nplet"]
    # Initialize plot
    plt.figure(figsize=(14, 6), num=num)
    sns.set_style("whitegrid")
    ax = sns.violinplot(
        data=nplet_sample,
        x="State",
        y=selected_measure,
        hue="State",  # 👈 add this
        legend=False,
        inner="box",
        palette="tab20",
        dodge=False,
        alpha=0.7,
        cut=0,
        order=custom_order,
    )
    strip = sns.stripplot(
        data=nplet_sample,
        x="State",
        y=selected_measure,
        hue="State",  # 👈 add this
        legend=False,
        dodge=False,
        jitter=True,
        alpha=1,
        size=3,
        palette="tab20",
        order=custom_order,
        ax=ax,
    )

    # Annotate number of samples on top of each violin
    y_max = nplet_sample[selected_measure].max()  # Adjust spacing for bars
    y_min = nplet_sample[selected_measure].min()  # Adjust spacing for bars
    bar_height = (y_max - y_min) * 0.1  # Vertical space between bars
    # Annotate sample sizes
    for i, state in enumerate(custom_order):
        n_samples = len(nplet_sample[nplet_sample["State"] == state])
        plt.text(
            i,
            y_min - bar_height * 0.8,
            rf"$n={n_samples}$",
            ha="center",
            fontweight="bold",
        )

    # Beautify plot
    plt.suptitle(title)
    plt.xlabel("")
    plt.legend(fontsize=10)
    plt.ylabel(selected_measure)
    plt.xticks(rotation=30, ha="right", fontsize=12)
    plt.ylim(y_min - bar_height, y_max * 1.2)
    plt.tight_layout()
    # plt.savefig(f"{folder_path}/{selected_measure}_{nplet_name}.png")
    # plt.close("all")
    # Show plot
    # plt.show()


_super = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def sci_label(x):
    if x == 0:
        return "0"
    return f"{x:.1f}"


cocomac_table = {
    1: ("TCpol", "R"),
    2: ("TCs", "R"),
    3: ("Amyg", "R"),
    4: ("PFCoi", "R"),
    5: ("Ia", "R"),
    6: ("PFCom", "R"),
    7: ("TCc", "R"),
    8: ("PFCol", "R"),
    9: ("TCi", "R"),
    10: ("PHC", "R"),
    11: ("G", "R"),
    12: ("PMCvl", "R"),
    13: ("VACv", "R"),
    14: ("Ip", "R"),
    15: ("PFCpol", "R"),
    16: ("HC", "R"),
    17: ("CCs", "R"),
    18: ("PFCvl", "R"),
    19: ("V2", "R"),
    20: ("PFCm", "R"),
    21: ("TCv", "R"),
    22: ("VACd", "R"),
    23: ("V1", "R"),
    24: ("PFCcl", "R"),
    25: ("A2", "R"),
    26: ("CCr", "R"),
    27: ("CCp", "R"),
    28: ("CCa", "R"),
    29: ("S2", "R"),
    30: ("S1", "R"),
    31: ("A1", "R"),
    32: ("M1", "R"),
    33: ("PCi", "R"),
    34: ("PCm", "R"),
    35: ("PFCdm", "R"),
    36: ("PCip", "R"),
    37: ("PCs", "R"),
    38: ("FEF", "R"),
    39: ("PFCdl", "R"),
    40: ("PMCm", "R"),
    41: ("PMCdl", "R"),
    42: ("TCpol", "L"),
    43: ("TCs", "L"),
    44: ("Amyg", "L"),
    45: ("PFCoi", "L"),
    46: ("Ia", "L"),
    47: ("PFCom", "L"),
    48: ("TCc", "L"),
    49: ("PFCol", "L"),
    50: ("TCi", "L"),
    51: ("PHC", "L"),
    52: ("G", "L"),
    53: ("PMCvl", "L"),
    54: ("VACv", "L"),
    55: ("Ip", "L"),
    56: ("PFCpol", "L"),
    57: ("HC", "L"),
    58: ("CCs", "L"),
    59: ("PFCvl", "L"),
    60: ("V2", "L"),
    61: ("PFCm", "L"),
    62: ("TCv", "L"),
    63: ("VACd", "L"),
    64: ("V1", "L"),
    65: ("PFCcl", "L"),
    66: ("A2", "L"),
    67: ("CCr", "L"),
    68: ("CCp", "L"),
    69: ("CCa", "L"),
    70: ("S2", "L"),
    71: ("S1", "L"),
    72: ("A1", "L"),
    73: ("M1", "L"),
    74: ("PCi", "L"),
    75: ("PCm", "L"),
    76: ("PFCdm", "L"),
    77: ("PCip", "L"),
    78: ("PCs", "L"),
    79: ("FEF", "L"),
    80: ("PFCdl", "L"),
    81: ("PMCm", "L"),
    82: ("PMCdl", "L"),
}


def plot_cocomac_regions(
    regions,
    colors,
    names=None,
    cocomac_names=False,
    file_path="data/visualization/",
    show=True,
    distance=1,
):
    """
    Plot selected CoCoMac regions on the macaque cortical surface using per-vertex RGB colors.

    Parameters
    ----------
    regions : list[int] (0-based)
    colors  : list[str] (hex colors, one per region)
    names   : list[str] or None
        Legend labels. Empty list + cocomac_names=True → use CoCoMac abbreviations.
        Empty list + cocomac_names=False → no legend.
    cocomac_names : bool
    """
    if names is None:
        names = []
    if len(names) not in (0, len(regions)):
        raise ValueError("names must be empty or the same length as regions")

    regions_1b = (np.array(regions) + 1).tolist()

    if len(names) == 0:
        final_names = (
            [f"{cocomac_table[rid][0]} ({cocomac_table[rid][1]})" for rid in regions_1b]
            if cocomac_names
            else None
        )
    else:
        final_names = list(names)

    surf_file = file_path + "f99_surface_147k.gii"
    label_file = file_path + "f99_regionMapping_147k_84.gii"

    coords, faces = surface.load_surf_mesh(surf_file)
    region_map = nib.load(label_file).darrays[0].data.astype(int)

    def _hex_to_rgb255(c):
        return (np.array(mcolors.to_rgb(c)) * 255).astype(np.uint8)

    region_color_rgb = {
        rid: _hex_to_rgb255(col) for rid, col in zip(regions_1b, colors)
    }

    n_vertices = coords.shape[0]
    vec2coco = np.concatenate([np.arange(0, 41), np.arange(42, 83)])
    bg = np.array([245, 245, 220], dtype=np.uint8)
    vertex_rgb = np.tile(bg, (region_map.shape[0], 1)).astype(np.uint8)

    for idx, coco_val in enumerate(vec2coco):
        rid = idx + 1
        if rid in region_color_rgb:
            vertex_rgb[region_map == coco_val] = region_color_rgb[rid]

    coords_L = coords[: n_vertices // 2]
    faces_L = faces[np.all(faces < n_vertices // 2, axis=1)]
    rgb_L = vertex_rgb[: n_vertices // 2]

    coords_R = coords[n_vertices // 2 :]
    faces_R = faces[np.all(faces >= n_vertices // 2, axis=1)] - n_vertices // 2
    rgb_R = vertex_rgb[n_vertices // 2 :]

    views = {
        "lateral_L": dict(eye=dict(x=-3.0 * distance, y=0, z=0)),
        "medial_L": dict(eye=dict(x=2.6 * distance, y=0, z=0)),
        "medial_R": dict(eye=dict(x=-2.6 * distance, y=0, z=0)),
        "lateral_R": dict(eye=dict(x=3.0 * distance, y=0, z=0)),
        "top": dict(eye=dict(x=0, y=0, z=2.2 * distance), up=dict(x=0, y=1, z=0)),
        "bottom": dict(eye=dict(x=0, y=0, z=-2.2 * distance), up=dict(x=0, y=1, z=0)),
    }

    fig = make_subplots(
        rows=2,
        cols=3,
        specs=[[{"type": "surface"}] * 3, [{"type": "surface"}] * 3],
        horizontal_spacing=0.02,
        vertical_spacing=0.01,
    )

    def _add(row, col, crd, fcs, rgb, cam):
        fig.add_trace(
            go.Mesh3d(
                x=crd[:, 0],
                y=crd[:, 1],
                z=crd[:, 2],
                i=fcs[:, 0],
                j=fcs[:, 1],
                k=fcs[:, 2],
                vertexcolor=[f"rgb({r},{g},{b})" for r, g, b in rgb],
                showscale=False,
                lighting=dict(ambient=0.8, diffuse=0.6, roughness=0.9),
            ),
            row=row,
            col=col,
        )
        fig.update_scenes(
            dict(
                xaxis=dict(visible=False),
                yaxis=dict(visible=False),
                zaxis=dict(visible=False),
                camera=cam,
                aspectmode="data",
            ),
            row=row,
            col=col,
        )

    _add(1, 1, coords_R, faces_R, rgb_R, views["medial_R"])
    _add(1, 3, coords_L, faces_L, rgb_L, views["medial_L"])
    _add(2, 3, coords_L, faces_L, rgb_L, views["lateral_L"])
    _add(2, 1, coords_R, faces_R, rgb_R, views["lateral_R"])
    _add(1, 2, coords, faces, vertex_rgb, views["top"])
    _add(2, 2, coords, faces, vertex_rgb, views["bottom"])

    if final_names is not None:
        for name, col in zip(final_names, colors):
            fig.add_trace(
                go.Scatter3d(
                    x=[None],
                    y=[None],
                    z=[None],
                    mode="markers",
                    marker=dict(size=16, color=col),
                    name=name,
                )
            )

    fig.update_layout(height=800, width=1000)
    if show:
        fig.show()


def plot_synergy_dissociation(animal_summary, animal):
    """Plot held-out animal-balanced model accuracy and individual animal/class units."""
    model_styles = {
        "omega_direction": ("Omega, direction enforced", "#c43c39", "-"),
        "mean_fc_same_regions": ("Mean FC, same regions", "#4c78a8", "-"),
        "fc_vector_same_regions": ("FC vector, same regions", "#59a14f", "-"),
        "fc_vector_plus_omega": ("FC vector + Omega", "#b279a2", "-"),
        "best_pairwise_anywhere": ("Best pairwise anywhere", "#777777", "--"),
    }
    datasets = sorted(animal_summary["dataset"].dropna().unique())
    fig, axes = plt.subplots(1, max(len(datasets), 1), figsize=(6 * max(len(datasets), 1), 4.5), squeeze=False)
    for column, dataset in enumerate(datasets):
        ax = axes[0, column]
        dataset_summary = animal_summary.loc[animal_summary["dataset"] == dataset]
        dataset_animal = animal.loc[animal["dataset"] == dataset]
        for offset, (model, (label, color, linestyle)) in enumerate(model_styles.items()):
            summary = dataset_summary.loc[dataset_summary["model"] == model].sort_values("order")
            units = dataset_animal.loc[dataset_animal["model"] == model]
            if summary.empty:
                continue
            ax.plot(
                summary["order"], summary["balanced_accuracy"],
                color=color, linestyle=linestyle, marker="o", label=label,
            )
            ax.scatter(
                units["order"] + (offset - 2) * 0.025, units["accuracy"],
                color=color, alpha=0.2, s=14,
            )
        ax.axhline(0.5, color="black", linestyle=":", linewidth=1)
        ax.set(title=dataset, xlabel="N-plet order", ylabel="Held-out balanced accuracy")
        ax.set_xticks(sorted(dataset_summary["order"].unique()))
        ax.set_ylim(0, 1)
    if datasets:
        axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Dissociation on held-out animals")
    fig.tight_layout()
    return fig


def export_cocomac_pngs(map_specs, surface_directory):
    """Export (path, plotting-keyword-dict) pairs in bounded, four-image batches."""
    for start in range(0, len(map_specs), 4):
        batch = map_specs[start:start + 4]
        figures = [
            plot_cocomac_region_values(
                file_path=surface_directory, show=False, **options
            )
            for _, options in batch
        ]
        pio.write_images(
            figures, [str(path) for path, _ in batch], scale=1.5,
            width=[figure.layout.width for figure in figures],
            height=[figure.layout.height for figure in figures],
        )
        print(f"Saved brain-map PNGs: {start + len(batch)}/{len(map_specs)}")
        del figures


def export_descriptive_region_maps(region_values, run_dir, surface_directory):
    """Export Stage-6 maps and layouts, using shared symmetric colour limits."""
    run_dir = Path(run_dir)
    required = {"dataset", "map", "polarity", "order", "region", "observed",
                "null_mean", "null_sd", "z", "value", "normalization", "status"}
    if not required.issubset(region_values.columns):
        raise ValueError(
            "MA,DBS/relabeling=observed/order=all/polarity=both/region=all: "
            f"missing region-value columns {required - set(region_values.columns)}."
        )
    expected = {
        (dataset, map_name, polarity, order)
        for dataset in ("MA", "DBS")
        for map_name in ("A", "B", "C")
        for polarity in (-1, 1)
        for order in (("all",) if map_name == "A" else
                      ("all", *(f"n{n}" for n in range(3, 10))))
    }
    expected.update((dataset, "summary", 0, "all") for dataset in ("MA", "DBS"))
    groups = region_values.groupby(["dataset", "map", "polarity", "order"], sort=False)
    actual = set(groups.groups)
    if actual != expected:
        raise ValueError(
            f"Descriptive maps: missing units {expected - actual}; unexpected units {actual - expected}; "
            "relabeling=observed, region=all."
        )
    vectors = {}
    for key, local in groups:
        context = f"{key[0]}/relabeling=observed/order={key[3]}/polarity={key[2]}/map={key[1]}"
        local = local.sort_values("region")
        if not np.array_equal(local["region"].to_numpy(), np.arange(82)):
            raise ValueError(f"{context}/region=all: expected exactly region indices 0-81.")
        values = local["value"].to_numpy(dtype=float)
        bad = np.flatnonzero(~np.isfinite(values))
        if len(bad):
            raise ValueError(f"{context}/region={bad.tolist()}: undefined map values.")
        if key[1] in ("B", "C"):
            statistics = local[["observed", "null_mean", "null_sd", "z"]].to_numpy(dtype=float)
            bad = np.flatnonzero(~np.isfinite(statistics).all(axis=1) | (statistics[:, 2] <= 0))
            if len(bad):
                raise ValueError(f"{context}/region={bad.tolist()}: undefined statistics or zero null SD.")
        if key[1] != "A" and not np.array_equal(local["z"].to_numpy(dtype=float), values):
            raise ValueError(f"{context}/region=all: map values do not match saved z.")
        if not local["status"].eq("descriptive").all():
            raise ValueError(f"{context}/region=all: all maps must be labelled descriptive.")
        vectors[key] = values
    limits = {
        "A": max(np.abs(v).max() for k, v in vectors.items() if k[1] == "A"),
        "BC": max(np.abs(v).max() for k, v in vectors.items() if k[1] in ("B", "C")),
        "summary": max(np.abs(v).max() for k, v in vectors.items() if k[1] == "summary"),
    }
    for name, limit in limits.items():
        if not np.isfinite(limit) or limit <= 0:
            raise ValueError(
                f"MA,DBS/relabeling=observed/order=all/polarity=both/region=all/map={name}: "
                "undefined or zero shared colour limit."
            )
    surface_directory = str(surface_directory)
    for filename in ("f99_surface_147k.gii", "f99_regionMapping_147k_84.gii"):
        path = Path(surface_directory).joinpath(filename)
        if not path.is_file():
            raise FileNotFoundError(
                f"MA,DBS/relabeling=observed/order=all/polarity=both/region=all: missing {path}"
            )
    surface_directory = surface_directory.rstrip("\\/") + os.sep
    titles = {
        "A": "node-strength d\u0303 (R \u2212 NR)",
        "B": "z vs permutation null",
        "C": "z vs permutation null",
        "summary": "z_C syn \u2212 z_C red",
    }
    paths = {}
    rows = []
    map_specs = []
    # Each exported map retains all six CoCoMac views; layouts tile those PNGs.
    for key, values in vectors.items():
        dataset, map_name, polarity, order = key
        direction = "negative" if polarity == -1 else "positive"
        limit = limits["BC" if map_name in ("B", "C") else map_name]
        title = f"{dataset}, map {map_name}, {order}, polarity {polarity}: descriptive"
        filename = (f"{dataset}_map_summary.png" if map_name == "summary" else
                    f"{dataset}_map{map_name}_{direction}_{order}.png")
        path = run_dir.joinpath(filename)
        map_specs.append((path, dict(
            values=values, cmap_name="RdBu_r", vmin=-limit, vmax=limit,
            colorbar_title=titles[map_name], title=title,
        )))
        paths[key] = path
        rows.append(dict(dataset=dataset, map=map_name, polarity=polarity,
                         order=order, vmax=limit, path=str(path), status="descriptive"))
    export_cocomac_pngs(map_specs, surface_directory)
    for dataset in ("MA", "DBS"):
        for order in ("all", *(f"n{n}" for n in range(3, 10))):
            columns = ("A", "B", "C") if order == "all" else ("B", "C")
            figure, axes = plt.subplots(2, len(columns), figsize=(6 * len(columns), 9))
            for row, polarity in enumerate((1, -1)):
                for col, map_name in enumerate(columns):
                    axis = axes[row, col]
                    axis.imshow(plt.imread(paths[dataset, map_name, polarity, order]))
                    axis.set_axis_off()
            figure.suptitle(
                f"{dataset}: descriptive, {order}; rows redundant (+), synergistic (-); "
                f"columns {', '.join(columns)}"
            )
            figure.tight_layout()
            figure.savefig(run_dir.joinpath(f"{dataset}_maps_{order}.png"), dpi=160)
            plt.close(figure)
    return pd.DataFrame(rows)


def plot_synergy_pairwise_silence(predictions):
    """Plot fold-centered held-out Omega and matched-region mean FC by class and animal."""
    models = predictions.loc[predictions["model"] == "omega_direction"].copy()
    datasets = sorted(models["dataset"].dropna().unique())
    fig, axes = plt.subplots(
        2, max(len(datasets), 1),
        figsize=(5 * max(len(datasets), 1), 7),
        squeeze=False,
        sharex="col",
    )
    markers = {1: "o", 0: "s"}
    for column, dataset in enumerate(datasets):
        subset = models.loc[models["dataset"] == dataset].copy()
        colors = plt.get_cmap("tab10")
        animals = sorted(subset["animal"].astype(str).unique())
        animal_colors = {
            animal: colors(index % 10) for index, animal in enumerate(animals)
        }
        subset["centered_omega"] = subset["raw_omega"] - subset["training_median_NR"]
        subset["centered_fc"] = subset["raw_fc_mean"] - subset["training_median_fc_NR"]
        for responsive, marker in markers.items():
            group = subset.loc[subset["responsive"] == responsive]
            label = "Responsive" if responsive else "Non-responsive"
            for animal in animals:
                animal_rows = group.loc[group["animal"].astype(str) == animal]
                if animal_rows.empty:
                    continue
                axes[0, column].scatter(
                    animal_rows["order"], animal_rows["centered_omega"],
                    color=animal_colors[animal], marker=marker, alpha=0.65, s=22,
                    label=f"{animal} ({label})",
                )
                axes[1, column].scatter(
                    animal_rows["order"], animal_rows["centered_fc"],
                    color=animal_colors[animal], marker=marker, alpha=0.65, s=22,
                )
        axes[0, column].axhline(0, color="black", linestyle=":", linewidth=1)
        axes[1, column].axhline(0, color="black", linestyle=":", linewidth=1)
        axes[0, column].set_title(dataset)
        axes[0, column].set_ylabel("Omega - training NR median")
        axes[1, column].set_ylabel("Mean FC - training NR median")
        axes[1, column].set_xlabel("N-plet order")
        axes[1, column].set_xticks(sorted(subset["order"].unique()))
    if datasets:
        handles, labels = axes[0, 0].get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels, loc="upper center", ncol=min(5, len(labels)), frameon=False, fontsize=8)
    fig.suptitle("Held-out synergy and matched-region pairwise values")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    return fig


def plot_synergy_animal_consistency(animal):
    """Compare Omega and matched-region FC-vector accuracy per animal/class unit."""
    keys = ["dataset", "order", "animal", "responsive"]
    omega = animal.loc[animal["model"] == "omega_direction", keys + ["accuracy"]].rename(
        columns={"accuracy": "omega_accuracy"},
    )
    pairwise = animal.loc[
        animal["model"] == "fc_vector_same_regions", keys + ["accuracy"],
    ].rename(columns={"accuracy": "fc_vector_accuracy"})
    points = omega.merge(pairwise, on=keys, how="inner")
    markers = {"MA": "o", "DBS": "^"}
    colors = {1: "#4c78a8", 0: "#c43c39"}
    fig, ax = plt.subplots(figsize=(6, 6))
    for dataset, marker in markers.items():
        subset = points.loc[points["dataset"] == dataset]
        for responsive, color in colors.items():
            group = subset.loc[subset["responsive"] == responsive]
            if not group.empty:
                ax.scatter(
                    group["fc_vector_accuracy"], group["omega_accuracy"],
                    marker=marker, color=color, alpha=0.65,
                    label=f"{dataset} {'R' if responsive else 'NR'}",
                )
    ax.plot([0, 1], [0, 1], color="black", linestyle=":", linewidth=1)
    ax.set(
        xlabel="FC-vector animal/class accuracy",
        ylabel="Omega animal/class accuracy",
        title="Consistency across held-out animals",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig
    return fig


@lru_cache(maxsize=1)
def _cocomac_surface_geometry(surface_path, label_path, _surface_mtime, _label_mtime):
    coords, faces = surface.load_surf_mesh(str(surface_path))
    region_map = nib.load(str(label_path)).darrays[0].data.astype(int)
    if region_map.shape != (len(coords),):
        raise ValueError(f"{label_path}: region labels do not match {surface_path}.")
    atlas_labels = np.concatenate([np.arange(0, 41), np.arange(42, 83)])
    region_indices = np.full(region_map.shape, 82, dtype=np.intp)
    for index, label in enumerate(atlas_labels):
        region_indices[region_map == label] = index
    half = len(coords) // 2
    faces_L = faces[np.all(faces < half, axis=1)]
    faces_R = faces[np.all(faces >= half, axis=1)] - half
    return coords, faces, region_indices, faces_L, faces_R


def plot_cocomac_region_values(
    values,
    file_path="data/visualization/",
    cmap_name="viridis",
    vmin=None,
    vmax=None,
    colorbar_title=None,
    show=True,
    fontsize=18,
    height=800,
    width=1000,
    distance=1,
    title="",
    region_mask=None,
):
    """
    Plot a scalar value per CoCoMac region (82 regions) on the f99 surface
    using a continuous colormap and a colorbar.

    Parameters
    ----------
    values : array-like, shape (82,)
        One value per CoCoMac region, 0-based index:
        values[0] -> region 1, values[81] -> region 82.
    file_path : str
        Folder containing f99_surface_147k.gii and f99_regionMapping_147k_84.gii.
    cmap_name : str
        Matplotlib colormap name (e.g. 'viridis', 'magma', 'coolwarm', 'RdBu_r', ...).
    vmin, vmax : float or None
        Color scale limits. If None, use min/max of `values`.
    colorbar_title : str or None
        Title for the colorbar (e.g. 'count', 'Ω', etc.).
    show : bool
        If True, call fig.show().
    region_mask : array-like of bool, shape (82,), optional
        Explicitly selected regions. Others are drawn gray, not assigned zero.
        Values must be finite on selected regions; off-mask NaNs are allowed.

    Notes
    -----
    Surface geometry is cached in memory until its path or modification time
    changes. Masked meshes omit unused vertices without removing any triangles.
    """

    values = np.asarray(values, dtype=float)
    if values.shape != (82,):
        raise ValueError("`values` must have length 82 (one per CoCoMac region).")
    if region_mask is not None:
        region_mask = np.asarray(region_mask)
        if region_mask.shape != (82,) or region_mask.dtype != np.dtype(bool):
            raise ValueError("`region_mask` must contain exactly 82 boolean values.")
        if not region_mask.any():
            raise ValueError("`region_mask` has no selected regions; record an unavailable map.")
        if not np.isfinite(values[region_mask]).all():
            raise ValueError("Selected regions contain undefined map values.")
        values = np.where(region_mask, values, np.nan)

    surface_directory = Path(file_path).resolve()
    surf_file = surface_directory.joinpath("f99_surface_147k.gii")
    label_file = surface_directory.joinpath("f99_regionMapping_147k_84.gii")
    coords, faces, region_indices, faces_L, faces_R = _cocomac_surface_geometry(
        surf_file, label_file, surf_file.stat().st_mtime_ns, label_file.stat().st_mtime_ns
    )
    n_vertices = coords.shape[0]

    selected_vertices = None
    if region_mask is not None:
        selected_vertices = np.append(region_mask, False)[region_indices]
        if not selected_vertices[faces].all(axis=1).any():
            raise ValueError("Selected regions have no complete triangles on the supplied surface.")

    # Index 82 preserves the atlas's existing zero-valued medial-wall holes.
    vertex_vals = np.append(values, 0.0)[region_indices]
    # --- Hemisphere split ---
    coords_L = coords[: n_vertices // 2]
    vals_L = vertex_vals[: n_vertices // 2]

    coords_R = coords[n_vertices // 2 :]
    vals_R = vertex_vals[n_vertices // 2 :]

    coords_all = coords
    faces_all = faces
    vals_all = vertex_vals

    # --- Color scale limits ---
    if vmin is None:
        vmin = float(np.nanmin(values))
    if vmax is None:
        vmax = float(np.nanmax(values))

    # --- Build Plotly colorscale from matplotlib colormap ---
    cmap = cm.get_cmap(cmap_name, 256)
    colorscale = [[i / 255, mcolors.to_hex(cmap(i))] for i in range(256)]

    # --- Camera views (same as before) ---
    views = {
        "lateral_L": dict(eye=dict(x=-3.0 * distance, y=0, z=0)),
        "medial_L": dict(eye=dict(x=2.6 * distance, y=0, z=0)),
        "medial_R": dict(eye=dict(x=-2.6 * distance, y=0, z=0)),
        "lateral_R": dict(eye=dict(x=3.0 * distance, y=0, z=0)),
        "top": dict(eye=dict(x=0, y=0, z=2.2 * distance), up=dict(x=0, y=1, z=0)),
        "bottom": dict(eye=dict(x=0, y=0, z=-2.2 * distance), up=dict(x=0, y=1, z=0)),
    }

    # --- Figure layout (2x3: medial R, top, medial L / lateral R, bottom, lateral L) ---
    fig = make_subplots(
        rows=2,
        cols=3,
        specs=[
            [{"type": "surface"}, {"type": "surface"}, {"type": "surface"}],
            [{"type": "surface"}, {"type": "surface"}, {"type": "surface"}],
        ],
        horizontal_spacing=0.02,
        vertical_spacing=0.00,
    )

    def add_brain(row, col, crd, fcs, vals, camera, showscale=False, selected=None):
        fig.update_scenes(
            dict(
                xaxis=dict(visible=False),
                yaxis=dict(visible=False),
                zaxis=dict(visible=False),
                camera=camera,
                aspectmode="data",
            ),
            row=row,
            col=col,
        )
        if selected is not None:
            selected_faces = selected[fcs].all(axis=1)
            background = fcs[~selected_faces]
            if len(background):
                vertices, remapped = np.unique(background, return_inverse=True)
                background_coords = crd[vertices]
                background = remapped.reshape(background.shape).astype(background.dtype, copy=False)
                fig.add_trace(
                    go.Mesh3d(
                        x=background_coords[:, 0], y=background_coords[:, 1], z=background_coords[:, 2],
                        i=background[:, 0], j=background[:, 1], k=background[:, 2],
                        color="#bdbdbd", showscale=False, hoverinfo="skip",
                        lighting=dict(ambient=0.8, diffuse=0.6, roughness=0.9),
                    ),
                    row=row, col=col,
                )
            fcs = fcs[selected_faces]
            if len(fcs):
                vertices, remapped = np.unique(fcs, return_inverse=True)
                crd, vals = crd[vertices], vals[vertices]
                fcs = remapped.reshape(fcs.shape).astype(fcs.dtype, copy=False)
        if not len(fcs):
            return
        tickvals = np.linspace(vmin, vmax, 5)
        ticktext = [sci_label(v) for v in tickvals]
        mesh = go.Mesh3d(
                x=crd[:, 0],
                y=crd[:, 1],
                z=crd[:, 2],
                i=fcs[:, 0],
                j=fcs[:, 1],
                k=fcs[:, 2],
                intensity=vals.astype(float),
                colorscale=colorscale,
                cmin=vmin,
                cmax=vmax,
                showscale=showscale,
                colorbar=(
                    dict(
                        title=dict(
                            text=colorbar_title,
                            font=dict(size=fontsize),
                        ),
                        tickfont=dict(size=fontsize),
                        tickvals=tickvals.tolist(),
                        ticktext=ticktext,
                        thickness=15,
                        len=0.7,
                        x=1.15,
                        xanchor="center",
                        y=0.5,
                    )
                    if showscale
                    else None
                ),
                lighting=dict(ambient=0.8, diffuse=0.6, roughness=0.9),
            )
        fig.add_trace(mesh, row=row, col=col)

    # Add hemispheres and top/bottom; show colorbar only once (e.g., top view)
    mask_L = selected_vertices[: n_vertices // 2] if selected_vertices is not None else None
    mask_R = selected_vertices[n_vertices // 2 :] if selected_vertices is not None else None
    add_brain(1, 1, coords_R, faces_R, vals_R, views["medial_R"], selected=mask_R)
    add_brain(1, 3, coords_L, faces_L, vals_L, views["medial_L"], selected=mask_L)
    add_brain(2, 3, coords_L, faces_L, vals_L, views["lateral_L"], selected=mask_L)
    add_brain(2, 1, coords_R, faces_R, vals_R, views["lateral_R"], selected=mask_R)
    add_brain(1, 2, coords_all, faces_all, vals_all, views["top"], showscale=True, selected=selected_vertices)
    add_brain(2, 2, coords_all, faces_all, vals_all, views["bottom"], selected=selected_vertices)

    fig.update_layout(
        height=height,
        width=width,
        margin=dict(l=0, r=0, t=90, b=0),
        title=dict(
            text=title,
            x=0.5,
            xanchor="center",
            yanchor="top",
            font=dict(size=fontsize),
        ),
    )

    if show:
        fig.show()

    return fig
