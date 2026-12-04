from .paths import relative_path
import torch
import matplotlib.colors as mcolors
import matplotlib.cm as cm
import numpy as np
from functools import lru_cache
import nibabel as nib
from nilearn import surface
import plotly.graph_objs as go
from plotly.subplots import make_subplots
from pathlib import Path

device = "cuda" if torch.cuda.is_available() else "cpu"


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














@lru_cache(maxsize=1)
def _cocomac_surface_geometry(surface_path, label_path, _surface_mtime, _label_mtime):
    coords, faces = surface.load_surf_mesh(str(surface_path))
    region_map = nib.load(str(label_path)).darrays[0].data.astype(int)
    if region_map.shape != (len(coords),):
        raise ValueError(f"{relative_path(label_path)}: region labels do not match {relative_path(surface_path)}.")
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
