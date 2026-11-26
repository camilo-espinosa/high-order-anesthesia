"""Resume dissociation checkpoints and save figures without opening plot windows."""

from pathlib import Path
from itertools import combinations
import hashlib
import json
import logging
import math
import os
import sys
import warnings

os.environ["TQDM_DISABLE"] = "1"

ROOT = next(
    (
        p
        for p in Path(__file__).resolve().parents
        if p.joinpath("src", "hoi_anesthesia").is_dir()
    ),
    None,
)
if ROOT is None:
    raise RuntimeError(
        "Keep this script inside the high-order-anesthesia repository."
    )
os.chdir(ROOT)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.formula.api as smf
import torch
from tqdm.auto import tqdm
from src.hoi_anesthesia.io import load_covariance_dict
from src.hoi_anesthesia.diagnostics import sample_nplets
from src.hoi_anesthesia.states import NONRESPONSIVE_STATES, RESPONSIVE_STATES
from src.hoi_anesthesia.thoi_utils import simulated_annealing_parallel
from src.hoi_anesthesia.utils import pairwise_fisher_z
from src.hoi_anesthesia.validation import (
    animal_balanced_weights,
    candidate_batches,
    load_classification_data,
    measure_values,
    weighted_median_by_candidate,
    weighted_roc_auc,
)


def display(*values):
    for value in values:
        print(value, flush=True)


print(f"Repository: {ROOT}")
print(f'Available device: {"CUDA" if torch.cuda.is_available() else "CPU"}')

from scipy.stats import norm

normal_median_absolute_deviation = float(norm.ppf(0.75))
normal_mad_scaling_factor = 1.0 / normal_median_absolute_deviation
MAD_FACTOR = round(normal_mad_scaling_factor, 4)

print(
    f"Standard-normal median absolute deviation: {normal_median_absolute_deviation:.10f}"
)
print(f"Inverse (Gaussian scaling factor): {normal_mad_scaling_factor:.10f}")
print(f"MAD_FACTOR used in this analysis: {MAD_FACTOR:.4f}")
DATASETS = ("MA", "DBS")
ORDERS = tuple(range(3, 10))
EXHAUSTIVE_ORDERS = (3, 4)
POLARITIES = (-1, 1)
K = 1_000
CONTEXT_SAMPLES = 100_000
BATCH_SIZE = 4096
SEED = 2026
SA = dict(
    repeat=100,
    max_iterations=20_000,
    early_stop=1_000,
    initial_temp=0.05,
    cooling_rate=0.99,
)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
COVARIANCE_PATH = ROOT.joinpath("data", "covariance_matrices_gc.h5")
METADATA_PATH = ROOT.joinpath("data", "scan_metadata.csv")

display(
    pd.DataFrame(
        [
            {"orders": "3-4", "context": "exhaustive", "ranking": "exhaustive"},
            {"orders": "5-9", "context": CONTEXT_SAMPLES, "ranking": "annealing"},
        ]
    )
)
display(pd.Series({"K": K, "batch_size": BATCH_SIZE, "seed": SEED, **SA}))

metadata = pd.read_csv(METADATA_PATH, dtype={"animal": str, "session": str, "run": str})
all_covariances = load_covariance_dict(COVARIANCE_PATH)
inputs = {}
block_tables = {}
size_rows = []
for dataset in DATASETS:
    covariances, scans = load_classification_data(all_covariances, metadata, dataset)
    labels = scans["responsive"].to_numpy(dtype=int)
    weights = animal_balanced_weights(labels, scans["animal"].to_numpy())
    scans["weight"] = weights
    blocks = (
        scans.groupby(["animal", "state"], sort=True)["responsive"]
        .agg(["first", "nunique"])
        .reset_index()
    )
    if not blocks["nunique"].eq(1).all():
        raise ValueError(f"{dataset}: a block contains multiple observed labels.")
    blocks = blocks.rename(columns={"first": "responsive"}).drop(columns="nunique")
    block_index = pd.MultiIndex.from_frame(blocks[["animal", "state"]])
    scan_block = block_index.get_indexer(
        pd.MultiIndex.from_frame(scans[["animal", "state"]])
    )
    if (scan_block < 0).any():
        raise ValueError(f"{dataset}: missing block assignment.")
    positive_blocks = tuple(
        np.flatnonzero(blocks["responsive"].to_numpy() == 1).tolist()
    )
    n_relabelings = math.comb(len(blocks), len(positive_blocks))
    expected = {"MA": (11, 165), "DBS": (7, 35)}[dataset]
    if (len(blocks), n_relabelings) != expected:
        raise ValueError(
            f"{dataset}: expected {expected}, got {(len(blocks), n_relabelings)}; review the protocol."
        )
    inputs[dataset] = dict(
        covariances=torch.as_tensor(covariances, dtype=torch.float64, device=DEVICE),
        scans=scans,
        labels=labels,
        weights=weights,
        scan_block=scan_block,
        positive_blocks=positive_blocks,
    )
    block_tables[dataset] = blocks
    print(
        f"{dataset}: {covariances.shape}; {len(blocks)} blocks; {n_relabelings} exact relabelings"
    )
    display(scans.head())
    display(
        scans.groupby(["animal", "state", "responsive"]).agg(
            scans=("scan_index", "size"),
            sessions=("session", "nunique"),
            weight=("weight", "sum"),
        )
    )
    for order in ORDERS:
        total = math.comb(covariances.shape[-1], order)
        context_count = total if order in EXHAUSTIVE_ORDERS else CONTEXT_SAMPLES
        if total < max(K, context_count):
            raise ValueError(
                f"{dataset}/n={order}: requested budget exceeds the candidate space."
            )
        bytes_per_candidate = len(scans) * (2 + math.comb(order, 2)) * 8 + order * 2
        size_rows.append(
            dict(
                dataset=dataset,
                order=order,
                all_candidates=total,
                context_candidates=context_count,
                measure_GiB=context_count * bytes_per_candidate / 2**30,
            )
        )
if len({item["covariances"].shape[-1] for item in inputs.values()}) != 1:
    raise ValueError(
        "MA and DBS require the same regional atlas for shared samples and overlap."
    )
N_REGIONS = inputs["MA"]["covariances"].shape[-1]
if N_REGIONS != 82:
    raise ValueError(
        "The supplied CoCoMac visualization requires the fixed 82-region atlas."
    )
display(pd.DataFrame(size_rows))


def save_table(frame, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def save_arrays(path, **arrays):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


RUN_DIR = ROOT.joinpath("results", "R_1_A_omega_fc_dissociation")
RUN_DIR.mkdir(parents=True, exist_ok=True)
for dataset in DATASETS:
    for name, frame in (("scans", inputs[dataset]["scans"]), ("blocks", block_tables[dataset])):
        path = RUN_DIR.joinpath(f"{dataset}_{name}.csv")
        if path.exists():
            saved = pd.read_csv(
                path, dtype={column: str for column in ("animal", "session", "run") if column in frame},
                float_precision="round_trip",
            )
            pd.testing.assert_frame_equal(
                saved, frame.reset_index(drop=True), check_dtype=False, obj=str(path)
            )
            print(f"Reusing {path.name}")
        else:
            save_table(frame, path)
print(f"Outputs: {RUN_DIR}")


@torch.no_grad()
def candidate_measures(covariances, nplets):
    candidates = torch.as_tensor(nplets, dtype=torch.long, device=DEVICE)
    omega = measure_values(covariances, candidates, "omega", BATCH_SIZE)
    edges = pairwise_fisher_z(covariances, candidates)
    mean_fc = edges.mean(dim=-1)
    if not torch.isfinite(omega).all() or not torch.isfinite(edges).all():
        raise ValueError(
            f"Non-finite measures for candidate regions {candidates.cpu().tolist()[:5]}."
        )
    return omega, mean_fc, edges


def store_measures(dataset, order, nplets=None):
    mode = "exhaustive" if nplets is None else "sample"
    path = RUN_DIR.joinpath(f"{dataset}_n{order}_{mode}_measures.h5")
    count = math.comb(N_REGIONS, order) if nplets is None else len(nplets)
    n_scans = len(inputs[dataset]["scans"])
    n_edges = math.comb(order, 2)
    if path.exists():
        with h5py.File(path, "r") as stored:
            shapes = {
                "nplets": (count, order),
                "omega": (count, n_scans),
                "mean_fc": (count, n_scans),
                "edges": (count, n_scans, n_edges),
            }
            if any(
                name not in stored or stored[name].shape != shape
                for name, shape in shapes.items()
            ):
                raise ValueError(f"Invalid measure checkpoint: {path}")
        print(f"Reusing {path.name}")
        return path
    batches = (
        candidate_batches(N_REGIONS, order, BATCH_SIZE)
        if nplets is None
        else (
            nplets[start : start + BATCH_SIZE] for start in range(0, count, BATCH_SIZE)
        )
    )
    temporary = path.with_suffix(".h5.tmp")
    with h5py.File(temporary, "w") as stored:
        stored.attrs["mode"] = mode
        stored.attrs["scan_table"] = f"{dataset}_scans.csv"
        stored.attrs["seed"] = SEED + order
        chunk = min(BATCH_SIZE, count)
        stored.create_dataset(
            "nplets",
            (count, order),
            dtype="int16",
            chunks=(chunk, order),
            compression="gzip",
        )
        for name in ("omega", "mean_fc"):
            stored.create_dataset(
                name,
                (count, n_scans),
                dtype="float64",
                chunks=(chunk, n_scans),
                compression="gzip",
            )
        stored.create_dataset(
            "edges",
            (count, n_scans, n_edges),
            dtype="float64",
            chunks=(chunk, n_scans, n_edges),
            compression="gzip",
        )
        stored.create_dataset(
            "edge_positions", data=np.array(list(combinations(range(order), 2)))
        )
        offset = 0
        for batch in tqdm(
            batches,
            total=math.ceil(count / BATCH_SIZE),
            desc=f"{dataset} n={order} label-free",
        ):
            regions = np.asarray(batch, dtype=np.int16)
            omega, mean_fc, edges = candidate_measures(
                inputs[dataset]["covariances"], regions
            )
            stop = offset + len(regions)
            stored["nplets"][offset:stop] = regions
            for name, values in (
                ("omega", omega),
                ("mean_fc", mean_fc),
                ("edges", edges),
            ):
                stored[name][offset:stop] = values.cpu().numpy()
            offset = stop
        if offset != count:
            raise ValueError(
                f"{dataset}/n={order}: incomplete enumeration ({offset}/{count})."
            )
        stored.flush()
    temporary.replace(path)
    print(f"Saved {path.name}: {count:,} candidates")
    return path


def selected_measures(dataset, regions):
    order = regions.shape[1]
    if order not in EXHAUSTIVE_ORDERS:
        return candidate_measures(inputs[dataset]["covariances"], regions)
    # Count combinations skipped before each chosen region to recover its exhaustive row.
    indices = []
    for candidate in regions:
        row, previous = 0, -1
        for position, region in enumerate(candidate):
            remaining = order - position
            row += math.comb(N_REGIONS - previous - 1, remaining) - math.comb(
                N_REGIONS - int(region), remaining
            )
            previous = int(region)
        indices.append(row)
    indices = np.array(indices, dtype=np.int64)
    sorting = np.argsort(indices)
    restore = np.argsort(sorting)
    with h5py.File(measure_paths[dataset, order], "r") as stored:
        sorted_indices = indices[sorting]
        if not np.array_equal(stored["nplets"][sorted_indices][restore], regions):
            raise ValueError(
                f"{dataset}/n={order}: exhaustive row lookup does not match selected regions."
            )
        values = [
            torch.as_tensor(
                stored[name][sorted_indices][restore],
                dtype=torch.float64,
                device=DEVICE,
            )
            for name in ("omega", "mean_fc", "edges")
        ]
    return tuple(values)


measure_paths = {}
for dataset in DATASETS:
    for order in EXHAUSTIVE_ORDERS:
        measure_paths[dataset, order] = store_measures(dataset, order)
        with h5py.File(measure_paths[dataset, order], "r") as stored:
            print(
                dataset,
                order,
                {
                    name: stored[name].shape
                    for name in ("nplets", "omega", "mean_fc", "edges")
                },
            )
            display(
                pd.DataFrame(
                    {
                        "regions": [row.tolist() for row in stored["nplets"][:5]],
                        "Omega_scan_0": stored["omega"][:5, 0],
                        "mean_FC_scan_0": stored["mean_fc"][:5, 0],
                    }
                )
            )


for order in ORDERS:
    if order in EXHAUSTIVE_ORDERS:
        continue
    sample_path = RUN_DIR.joinpath(f"context_n{order}_indices.npz")
    if sample_path.exists():
        with np.load(sample_path, allow_pickle=False) as saved:
            sample = saved["nplets"]
            if int(saved["seed"]) != SEED + order:
                raise ValueError(f"Wrong sample seed: {sample_path}")
    else:
        sample = sample_nplets(
            N_REGIONS, order, CONTEXT_SAMPLES, np.random.default_rng(SEED + order)
        ).astype(np.int16)
        save_arrays(sample_path, nplets=sample, seed=np.array(SEED + order))
    if (
        sample.shape != (CONTEXT_SAMPLES, order)
        or not np.issubdtype(sample.dtype, np.integer)
        or np.any(sample < 0)
        or np.any(sample >= N_REGIONS)
        or np.any(np.diff(sample, axis=1) <= 0)
        or len(np.unique(sample, axis=0)) != CONTEXT_SAMPLES
    ):
        raise ValueError(f"Invalid saved sample: {sample_path}")
    print(
        f"n={order}: {len(sample):,} distinct candidates; seed={SEED + order}; {sample_path.name}"
    )
    display(pd.DataFrame(sample[:5], columns=[f"region_{i}" for i in range(order)]))
    for dataset in DATASETS:
        measure_paths[dataset, order] = store_measures(dataset, order, sample)
del sample


@torch.no_grad()
def robust_separability(values, labels, weights, context):
    # Rows are candidate scalar features; columns are scans.
    labels = torch.as_tensor(labels, dtype=torch.long, device=values.device)
    weights = torch.as_tensor(weights, dtype=torch.float64, device=values.device)
    if (
        values.ndim != 2
        or labels.shape != (values.shape[1],)
        or weights.shape != labels.shape
    ):
        raise ValueError(
            f"{context}: expected aligned (features, scans), labels and weights."
        )
    if not torch.all((labels == 0) | (labels == 1)) or not bool(
        (labels == 0).any() & (labels == 1).any()
    ):
        raise ValueError(f"{context}: both binary classes are required.")
    medians, mads = [], []
    for label in (1, 0):
        mask = labels == label
        local_values, local_weights = values[:, mask], weights[mask]
        median = weighted_median_by_candidate(local_values, local_weights)
        mad = MAD_FACTOR * weighted_median_by_candidate(
            (local_values - median[:, None]).abs(), local_weights
        )
        medians.append(median)
        mads.append(mad)
    denominator = ((mads[0].square() + mads[1].square()) / 2).sqrt()
    valid = torch.isfinite(denominator) & (denominator > 0)
    if not bool(valid.all()):
        bad = torch.nonzero(~valid).flatten().cpu().tolist()[:10]
        raise ValueError(
            f"{context}: zero/non-finite robust denominator at feature rows {bad}."
        )
    d = (medians[0] - medians[1]) / denominator
    if not bool(torch.isfinite(d).all()):
        raise ValueError(f"{context}: non-finite robust separability.")
    return d, medians[0], medians[1], mads[0], mads[1]


context_summaries = []
for dataset in DATASETS:
    for order in ORDERS:
        path = RUN_DIR.joinpath(f"{dataset}_n{order}_context_scores.csv")
        if path.exists():
            context_frame = pd.read_csv(path)
        else:
            pieces = []
            with h5py.File(measure_paths[dataset, order], "r") as stored:
                count = len(stored["nplets"])
                for start in tqdm(
                    range(0, count, BATCH_SIZE),
                    desc=f"{dataset} n={order} context scores",
                ):
                    stop = min(start + BATCH_SIZE, count)
                    results = {}
                    for name in ("omega", "mean_fc"):
                        values = torch.as_tensor(
                            stored[name][start:stop], dtype=torch.float64, device=DEVICE
                        )
                        d, median_r, median_nr, _, _ = robust_separability(
                            values,
                            inputs[dataset]["labels"],
                            inputs[dataset]["weights"],
                            f"{dataset}/n={order}/context/{name}/offset={start}",
                        )
                        results[f"d_{name}"] = d.cpu().numpy()
                        results[f"median_R_{name}"] = median_r.cpu().numpy()
                        results[f"median_NR_{name}"] = median_nr.cpu().numpy()
                    pieces.append(
                        pd.DataFrame(
                            {"candidate_index": np.arange(start, stop), **results}
                        )
                    )
            context_frame = pd.concat(pieces, ignore_index=True)
            save_table(context_frame, path)
        expected_count = (
            math.comb(N_REGIONS, order)
            if order in EXHAUSTIVE_ORDERS
            else CONTEXT_SAMPLES
        )
        numeric = context_frame.drop(columns="candidate_index").to_numpy()
        if (
            len(context_frame) != expected_count
            or not np.isfinite(numeric).all()
            or not np.array_equal(
                context_frame["candidate_index"], np.arange(expected_count)
            )
        ):
            raise ValueError(f"Invalid context-score checkpoint: {path}")
        print(f"{dataset} n={order}: saved scores align with HDF5 candidate indices")
        display(context_frame.head())
        display(context_frame[["d_omega", "d_mean_fc"]].describe())
        context_summaries.append(
            dict(
                dataset=dataset,
                order=order,
                candidates=len(context_frame),
                fraction_omega_positive=(context_frame["d_omega"] > 0).mean(),
                d_correlation=context_frame["d_omega"].corr(context_frame["d_mean_fc"]),
            )
        )
save_table(
    pd.DataFrame(context_summaries), RUN_DIR.joinpath("global_context_summary.csv")
)
for dataset in DATASETS:
    for order in ORDERS:
        background = pd.read_csv(
            RUN_DIR.joinpath(f"{dataset}_n{order}_context_scores.csv"),
            usecols=["d_omega", "d_mean_fc"],
        )
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
        axes[0].hist(background["d_omega"], bins=80, density=True)
        axes[0].set(xlabel="Signed robust d: Omega", ylabel="Density")
        axes[1].hist(
            background["d_mean_fc"].abs(), bins=80, density=True, color="tab:orange"
        )
        axes[1].set(xlabel="Absolute robust d: mean FC", ylabel="Density")
        density = axes[2].hexbin(
            background["d_omega"],
            background["d_mean_fc"].abs(),
            gridsize=55,
            bins="log",
            mincnt=1,
        )
        axes[2].set(
            xlabel="Signed robust d: Omega", ylabel="Absolute robust d: mean FC"
        )
        fig.colorbar(density, ax=axes[2], label="log10 count")
        mode = "exhaustive" if order in EXHAUSTIVE_ORDERS else "100,000 uniform samples"
        fig.suptitle(f"{dataset}, n={order}: global context ({mode})")
        fig.tight_layout()
        fig.savefig(RUN_DIR.joinpath(f"{dataset}_n{order}_global_context.png"), dpi=160)
        plt.close(fig)


def top_k_distinct(old_regions, old_scores, new_regions, new_scores):
    regions = np.concatenate((old_regions, np.asarray(new_regions, dtype=np.int16)))
    scores = np.concatenate((old_scores, np.asarray(new_scores, dtype=np.float64)))
    if not np.isfinite(scores).all() or len(regions) != len(scores):
        raise ValueError("Top-K archive requires one finite score per candidate.")
    # First occurrence of a tuple after this sort is its highest evaluated score.
    ordered = np.lexsort(
        tuple(regions[:, i] for i in range(regions.shape[1] - 1, -1, -1)) + (-scores,)
    )
    regions, scores = regions[ordered], scores[ordered]
    unique_regions, first = np.unique(regions, axis=0, return_index=True)
    unique_scores = scores[first]
    # np.unique returns lexicographic tuples; stable sorting preserves that tie rule.
    best = np.argsort(-unique_scores, kind="stable")[:K]
    return unique_regions[best], unique_scores[best]


def relabeling_code(positive_blocks):
    return "b" + "-".join(str(index) for index in positive_blocks)


def unit_name(dataset, order, polarity, code):
    direction = "negative" if polarity == -1 else "positive"
    return f"{dataset}_{code}_n{order}_{direction}"


def rank_candidates(dataset, order, polarity, labels, weights, code):
    stem = unit_name(dataset, order, polarity, code)
    path = RUN_DIR.joinpath(f"{stem}_ranking.npz")
    seed_text = f"{SEED}:{dataset}:{order}:{polarity}"
    direction_seed = int(hashlib.sha256(seed_text.encode()).hexdigest()[:8], 16)
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            regions, scores = saved["nplets"], saved["scores"]
            if (
                not np.array_equal(saved["labels"], labels)
                or not np.array_equal(saved["weights"], weights)
                or int(saved["seed"]) != direction_seed
                or regions.shape != (K, order)
                or scores.shape != (K,)
                or not np.isfinite(scores).all()
                or len(np.unique(regions, axis=0)) != K
                or np.any(np.diff(regions, axis=1) <= 0)
                or np.any(regions < 0)
                or np.any(regions >= N_REGIONS)
            ):
                raise ValueError(f"Invalid ranking checkpoint: {path}")
        return regions, scores
    archive_regions = np.empty((0, order), dtype=np.int16)
    archive_scores = np.empty(0, dtype=np.float64)
    if order in EXHAUSTIVE_ORDERS:
        with h5py.File(measure_paths[dataset, order], "r") as stored:
            count = len(stored["nplets"])
            for start in range(0, count, BATCH_SIZE):
                stop = min(start + BATCH_SIZE, count)
                omega = torch.as_tensor(
                    stored["omega"][start:stop], dtype=torch.float64, device=DEVICE
                )
                d, _, _, _, _ = robust_separability(
                    omega, labels, weights, f"{stem}/Omega/offset={start}"
                )
                archive_regions, archive_scores = top_k_distinct(
                    archive_regions,
                    archive_scores,
                    stored["nplets"][start:stop],
                    polarity * d.cpu().numpy(),
                )
    else:
        # The existing optimizer requires a callback. Archive every call, including rejected proposals.
        @torch.no_grad()
        def score_and_archive(candidates):
            nonlocal archive_regions, archive_scores
            omega, mean_fc, edges = candidate_measures(
                inputs[dataset]["covariances"], candidates
            )
            d, _, _, _, _ = robust_separability(
                omega, labels, weights, f"{stem}/annealing/Omega"
            )
            score = polarity * d
            archive_regions, archive_scores = top_k_distinct(
                archive_regions,
                archive_scores,
                candidates.cpu().numpy(),
                score.cpu().numpy(),
            )
            return score

        cuda_devices = [torch.cuda.current_device()] if DEVICE.type == "cuda" else []
        with torch.random.fork_rng(devices=cuda_devices):
            torch.random.default_generator.manual_seed(direction_seed)
            if DEVICE.type == "cuda":
                torch.cuda.manual_seed(direction_seed)
            simulated_annealing_parallel(
                inputs[dataset]["covariances"],
                order=order,
                covmat_precomputed=True,
                device=DEVICE,
                batch_size=BATCH_SIZE,
                largest=True,
                candidate_score=score_and_archive,
                progress_label=stem,
                verbose=logging.ERROR,
                **SA,
            )
    if len(archive_regions) != K:
        raise ValueError(
            f"{stem}: only {len(archive_regions)} distinct archived candidates; require K={K}."
        )
    save_arrays(
        path,
        nplets=archive_regions,
        scores=archive_scores,
        labels=labels,
        weights=weights,
        seed=np.array(direction_seed),
    )
    return archive_regions, archive_scores


observed_rankings = {}
for dataset in DATASETS:
    item = inputs[dataset]
    code = relabeling_code(item["positive_blocks"])
    for order in ORDERS:
        for polarity in POLARITIES:
            regions, scores = rank_candidates(
                dataset, order, polarity, item["labels"], item["weights"], code
            )
            observed_rankings[dataset, order, polarity] = (regions, scores)
            display(
                pd.DataFrame(
                    {
                        "rank": np.arange(1, 6),
                        "regions": [row.tolist() for row in regions[:5]],
                        "signed_d_omega": scores[:5],
                    }
                ).assign(dataset=dataset, order=order, polarity=polarity)
            )


def dissociation_table(
    dataset, order, polarity, regions, scores, labels, weights, code
):
    stem = unit_name(dataset, order, polarity, code)
    path = RUN_DIR.joinpath(f"{stem}_dissociation.csv")
    if path.exists():
        frame = pd.read_csv(path, float_precision="round_trip")
        if (
            len(frame) != K
            or not np.isfinite(frame.select_dtypes("number").to_numpy()).all()
            or not np.array_equal(frame["rank"], np.arange(1, K + 1))
            or not np.array_equal(
                np.array([json.loads(value) for value in frame["regions"]]), regions
            )
            or not np.allclose(frame["signed_d_omega"], scores, rtol=1e-10, atol=1e-12)
        ):
            raise ValueError(f"Invalid dissociation checkpoint: {path}")
        return frame
    rows = []
    y = torch.as_tensor(labels, dtype=torch.long, device=DEVICE)
    w = torch.as_tensor(weights, dtype=torch.float64, device=DEVICE)
    edge_positions = np.array(list(combinations(range(order), 2)))
    for start in range(0, K, BATCH_SIZE):
        local = regions[start : start + BATCH_SIZE]
        omega, mean_fc, edges = selected_measures(dataset, local)
        d_omega, median_r, median_nr, _, _ = robust_separability(
            omega, labels, weights, f"{stem}/Omega/{start}"
        )
        d_fc, _, _, _, _ = robust_separability(
            mean_fc, labels, weights, f"{stem}/meanFC/{start}"
        )
        edge_values = edges.permute(0, 2, 1).reshape(-1, len(labels))
        d_edges, _, _, _, _ = robust_separability(
            edge_values, labels, weights, f"{stem}/edges/{start}"
        )
        d_edges = d_edges.reshape(len(local), -1)
        best_index = d_edges.abs().argmax(dim=1)
        batch_indices = torch.arange(len(local), device=DEVICE)
        best_d = d_edges[batch_indices, best_index]
        best_values = edges[batch_indices, :, best_index]
        reference = torch.maximum(d_fc.abs(), best_d.abs())
        signed_omega = polarity * d_omega
        if not np.allclose(
            signed_omega.cpu().numpy(),
            scores[start : start + len(local)],
            rtol=1e-10,
            atol=1e-12,
        ):
            raise ValueError(
                f"{stem}: recomputed Omega scores do not match the ranking."
            )
        auc_omega = weighted_roc_auc(polarity * omega, y, w)
        auc_fc = weighted_roc_auc(
            torch.where(d_fc[:, None] >= 0, mean_fc, -mean_fc), y, w
        )
        auc_edge = weighted_roc_auc(
            torch.where(best_d[:, None] >= 0, best_values, -best_values), y, w
        )
        arrays = {
            name: value.cpu().numpy()
            for name, value in (
                ("signed_d_omega", signed_omega),
                ("median_R_omega", median_r),
                ("median_NR_omega", median_nr),
                ("d_mean_fc", d_fc),
                ("d_best_edge", best_d),
                ("pairwise_reference", reference),
                ("D", signed_omega - reference),
                ("auc_omega", auc_omega),
                ("auc_mean_fc", auc_fc),
                ("auc_best_edge", auc_edge),
                ("best_edge_index", best_index),
            )
        }
        for index, candidate in enumerate(local):
            edge_id = int(arrays["best_edge_index"][index])
            med_r = float(arrays["median_R_omega"][index])
            group = (
                "synergistic"
                if polarity == -1 and med_r < 0
                else "redundant" if polarity == 1 and med_r > 0 else "other"
            )
            rows.append(
                dict(
                    dataset=dataset,
                    order=order,
                    polarity=polarity,
                    relabeling=code,
                    rank=start + index + 1,
                    regions=json.dumps(candidate.tolist()),
                    best_edge=json.dumps(candidate[edge_positions[edge_id]].tolist()),
                    sign_group=group,
                    **{name: float(value[index]) for name, value in arrays.items()},
                )
            )
    frame = pd.DataFrame(rows)
    save_table(frame, path)
    return frame


def summarize_dissociation(negative, positive, context):
    synergy = negative.loc[negative["sign_group"] == "synergistic", "D"]
    redundancy = positive.loc[positive["sign_group"] == "redundant", "D"]
    if synergy.empty or redundancy.empty:
        logging.warning(
            "%s: empty sign-qualified subset (synergy=%d, redundancy=%d); "
            "recording undefined means/contrast, retaining this relabeling.",
            context, len(synergy), len(redundancy),
        )
    return dict(
        mean_D_negative=negative["D"].mean(),
        mean_D_positive=positive["D"].mean(),
        mean_D_synergy=synergy.mean(),
        mean_D_redundancy=redundancy.mean(),
        synergy_minus_redundancy=synergy.mean() - redundancy.mean(),
        n_synergistic=len(synergy),
        n_redundant=len(redundancy),
        synergy_status="empty subset" if synergy.empty else "defined",
        redundancy_status="empty subset" if redundancy.empty else "defined",
        contrast_status=(
            "undefined: empty sign-qualified subset"
            if synergy.empty or redundancy.empty else "defined"
        ),
        fraction_D_positive_negative=(negative["D"] > 0).mean(),
        fraction_D_positive_positive=(positive["D"] > 0).mean(),
    )


observed_details = {}
observed_summary_rows = []
for dataset in DATASETS:
    item = inputs[dataset]
    code = relabeling_code(item["positive_blocks"])
    for order in ORDERS:
        by_polarity = {}
        for polarity in POLARITIES:
            regions, scores = observed_rankings[dataset, order, polarity]
            frame = dissociation_table(
                dataset,
                order,
                polarity,
                regions,
                scores,
                item["labels"],
                item["weights"],
                code,
            )
            observed_details[dataset, order, polarity] = frame
            by_polarity[polarity] = frame
            display(
                frame[
                    [
                        "rank",
                        "regions",
                        "sign_group",
                        "signed_d_omega",
                        "pairwise_reference",
                        "D",
                        "auc_omega",
                        "auc_mean_fc",
                        "auc_best_edge",
                    ]
                ].head()
            )
        summary = summarize_dissociation(
            by_polarity[-1], by_polarity[1], f"{dataset}/observed/n={order}"
        )
        observed_summary_rows.append(
            dict(dataset=dataset, order=order, relabeling=code, **summary)
        )
observed_summary = pd.DataFrame(observed_summary_rows)
save_table(observed_summary, RUN_DIR.joinpath("observed_dissociation_summary.csv"))
display(observed_summary)


fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for axis, dataset in zip(axes, DATASETS):
    local = observed_summary.loc[observed_summary["dataset"] == dataset]
    axis.plot(
        local["order"], local["mean_D_synergy"], "o-", label="Sign-qualified synergy"
    )
    axis.plot(
        local["order"],
        local["mean_D_redundancy"],
        "s-",
        label="Sign-qualified redundancy",
    )
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set(title=dataset, xlabel="Order", ylabel="Mean D (selected candidates)")
    axis.legend()
fig.suptitle("Observed dissociation: selection-biased until stage 5")
fig.tight_layout()
fig.savefig(RUN_DIR.joinpath("observed_dissociation.png"), dpi=160)
plt.close(fig)


import time

null_rows = []
empty_subset_rows = []
print("Stage 5: starting; completed checkpoints will be reused.", flush=True)
last_status = 0.0
completed_units = 0
total_units = (
    sum({"MA": 165, "DBS": 35}[dataset] for dataset in DATASETS)
    * len(ORDERS)
    * len(POLARITIES)
)
for dataset in DATASETS:
    item = inputs[dataset]
    n_blocks = len(block_tables[dataset])
    n_positive = len(item["positive_blocks"])
    assignments = list(combinations(range(n_blocks), n_positive))
    for positive_blocks in assignments:
        code = relabeling_code(positive_blocks)
        labels = np.isin(item["scan_block"], positive_blocks).astype(int)
        weights = animal_balanced_weights(labels, item["scans"]["animal"].to_numpy())
        local_rows = []
        for order in ORDERS:
            by_polarity = {}
            for polarity in POLARITIES:
                now = time.monotonic()
                if now - last_status >= 5:
                    print(
                        f"Stage 5: {completed_units}/{total_units} units checked/completed; current {dataset}/{code}/n={order}/polarity={polarity}.",
                        flush=True,
                    )
                    last_status = now
                regions, scores = rank_candidates(
                    dataset, order, polarity, labels, weights, code
                )
                by_polarity[polarity] = dissociation_table(
                    dataset, order, polarity, regions, scores, labels, weights, code
                )
                completed_units += 1
            summary = summarize_dissociation(
                by_polarity[-1], by_polarity[1], f"{dataset}/{code}/n={order}"
            )
            local_rows.append(
                dict(
                    dataset=dataset,
                    relabeling=code,
                    order=order,
                    observed=positive_blocks == item["positive_blocks"],
                    **summary,
                )
            )
        completed = pd.DataFrame(local_rows)
        save_table(completed, RUN_DIR.joinpath(f"{dataset}_{code}_null_summary.csv"))
        empty = completed.loc[
            (completed["n_synergistic"] == 0) | (completed["n_redundant"] == 0)
        ]
        if not empty.empty:
            empty_subset_rows.extend(empty.to_dict("records"))
            save_table(
                pd.DataFrame(empty_subset_rows),
                RUN_DIR.joinpath("empty_sign_qualified_subsets.csv"),
            )
        null_rows.extend(local_rows)
null_summary = pd.DataFrame(null_rows)
for dataset in DATASETS:
    local = null_summary.loc[null_summary["dataset"] == dataset]
    expected = {"MA": 165, "DBS": 35}[dataset]
    if (
        len(local) != expected * len(ORDERS)
        or local.duplicated(["relabeling", "order"]).any()
        or not local.groupby("relabeling")["order"].nunique().eq(len(ORDERS)).all()
        or local.loc[local["observed"], "relabeling"].nunique() != 1
    ):
        raise ValueError(
            f"{dataset}: incomplete or duplicate exact null; do not compute p-values."
        )
save_table(null_summary, RUN_DIR.joinpath("exact_null_summary.csv"))
save_table(
    null_summary.loc[
        (null_summary["n_synergistic"] == 0) | (null_summary["n_redundant"] == 0)
    ],
    RUN_DIR.joinpath("empty_sign_qualified_subsets.csv"),
)
print(
    f"Stage 5 complete: {completed_units}/{total_units} units checked/completed.",
    flush=True,
)
display(
    null_summary.groupby("dataset").agg(
        relabelings=("relabeling", "nunique"), rows=("order", "size")
    )
)


STATISTICS = (
    "mean_D_negative",
    "mean_D_positive",
    "mean_D_synergy",
    "mean_D_redundancy",
    "synergy_minus_redundancy",
)
inference_rows = []
for dataset in DATASETS:
    local = null_summary.loc[null_summary["dataset"] == dataset]
    observed = observed_summary.loc[observed_summary["dataset"] == dataset].set_index(
        "order"
    )
    for statistic in STATISTICS:
        null_matrix = local.pivot(
            index="relabeling", columns="order", values=statistic
        ).reindex(columns=ORDERS)
        count_columns = {
            "mean_D_synergy": ("n_synergistic",),
            "mean_D_redundancy": ("n_redundant",),
            "synergy_minus_redundancy": ("n_synergistic", "n_redundant"),
        }.get(statistic, ())
        empty_units = pd.DataFrame(False, index=null_matrix.index, columns=null_matrix.columns)
        for column in count_columns:
            empty_units |= local.pivot(
                index="relabeling", columns="order", values=column
            ).reindex(index=null_matrix.index, columns=ORDERS).eq(0)
        values = null_matrix.to_numpy()
        if (np.isinf(values).any()
                or not np.array_equal(np.isnan(values), empty_units.to_numpy())):
            raise ValueError(
                f"{dataset}/{statistic}: invalid exact-null values not explained by recorded empty subsets."
            )
        family_defined = not empty_units.to_numpy().any()
        maxima = null_matrix.max(axis=1) if family_defined else None
        if not family_defined:
            logging.warning(
                "%s/%s: max-over-orders p-values undefined because at least one "
                "relabeling/order has an empty sign-qualified subset; no relabelings dropped.",
                dataset, statistic,
            )
        for order in ORDERS:
            value = observed.loc[order, statistic]
            observed_code = relabeling_code(inputs[dataset]["positive_blocks"])
            if not np.isclose(
                null_matrix.loc[observed_code, order], value, rtol=1e-12, atol=1e-12,
                equal_nan=True,
            ):
                raise ValueError(
                    f"{dataset}/{statistic}/n={order}: observed assignment does not reproduce observed summary."
                )
            order_defined = not empty_units[order].any()
            undefined_codes = null_matrix.index[empty_units[order]].tolist()
            inference_rows.append(
                dict(
                    dataset=dataset,
                    order=order,
                    statistic=statistic,
                    observed=value,
                    n_relabelings=len(null_matrix),
                    n_defined=int((~empty_units[order]).sum()),
                    undefined_relabelings=json.dumps(undefined_codes),
                    p_exact=(null_matrix[order] >= value).mean() if order_defined else np.nan,
                    p_fwer_orders=(maxima >= value).mean() if family_defined else np.nan,
                    status="defined" if order_defined else "undefined: empty sign-qualified subset in exact null",
                    fwer_status="defined" if family_defined else "undefined: empty sign-qualified subset in order family",
                    alternative="greater",
                )
            )
inference = pd.DataFrame(inference_rows)
save_table(inference, RUN_DIR.joinpath("exact_inference.csv"))
display(inference)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for axis, dataset in zip(axes, DATASETS):
    for statistic in ("mean_D_negative", "mean_D_positive", "synergy_minus_redundancy"):
        local = inference.loc[
            (inference["dataset"] == dataset) & (inference["statistic"] == statistic)
        ]
        axis.plot(local["order"], local["p_fwer_orders"], "o-", label=statistic)
    axis.axhline(0.05, color="black", linestyle="--", linewidth=0.8)
    axis.set(
        title=dataset,
        xlabel="Order",
        ylabel="Exact p, max-corrected across orders",
        ylim=(0, 1.02),
    )
    axis.legend(fontsize=8)
fig.tight_layout()
fig.savefig(RUN_DIR.joinpath("exact_inference.png"), dpi=160)
plt.close(fig)


animal_mean_pieces = []
exemplar_rows = []
exemplar_scan_pieces = []
exemplar_status_rows = []
for dataset in DATASETS:
    item = inputs[dataset]
    for order in ORDERS:
        for polarity in POLARITIES:
            detail = observed_details[dataset, order, polarity]
            group = "synergistic" if polarity == -1 else "redundant"
            eligible = detail.loc[detail["sign_group"] == group]
            exemplar_rank = None
            if eligible.empty:
                logging.warning(
                    "%s/n=%s/%s: no sign-qualified exemplar; recording empty subset, "
                    "omitting its exemplar model/plot only.",
                    dataset, order, group,
                )
            else:
                exemplar = eligible.sort_values(
                    ["D", "rank"], ascending=[False, True], kind="stable"
                ).iloc[0]
                exemplar_rank = int(exemplar["rank"])
                exemplar_rows.append(exemplar.to_dict())
            exemplar_status_rows.append(dict(
                dataset=dataset, order=order, polarity=polarity, sign_group=group,
                candidates=len(eligible), rank=exemplar_rank,
                status="empty subset: no exemplar" if eligible.empty else "defined",
            ))
            regions = np.array(
                [json.loads(value) for value in detail["regions"]], dtype=np.int16
            )
            for start in range(0, K, BATCH_SIZE):
                local = regions[start : start + BATCH_SIZE]
                omega, mean_fc, _ = selected_measures(dataset, local)
                omega_array, fc_array = omega.cpu().numpy(), mean_fc.cpu().numpy()
                for index, candidate in enumerate(local):
                    rank = start + index + 1
                    scan_values = item["scans"].copy()
                    scan_values["omega"] = omega_array[index]
                    scan_values["mean_fc"] = fc_array[index]
                    means = (
                        scan_values.groupby(
                            ["animal", "state", "responsive"], sort=True
                        )
                        .agg(
                            omega=("omega", "mean"),
                            mean_fc=("mean_fc", "mean"),
                            n_scans=("scan_index", "size"),
                        )
                        .reset_index()
                    )
                    means = means.assign(
                        dataset=dataset,
                        order=order,
                        polarity=polarity,
                        rank=rank,
                        regions=json.dumps(candidate.tolist()),
                    )
                    animal_mean_pieces.append(means)
                    if rank == exemplar_rank:
                        exemplar_scan_pieces.append(
                            scan_values.assign(
                                order=order,
                                polarity=polarity,
                                rank=rank,
                                regions=json.dumps(candidate.tolist()),
                            )
                        )
animal_means = pd.concat(animal_mean_pieces, ignore_index=True)
exemplars = pd.DataFrame(exemplar_rows, columns=detail.columns)
exemplar_scans = (
    pd.concat(exemplar_scan_pieces, ignore_index=True)
    if exemplar_scan_pieces else
    pd.DataFrame(columns=[
        *metadata.columns, "responsive", "weight", "omega", "mean_fc",
        "order", "polarity", "rank", "regions",
    ])
)
save_table(
    pd.DataFrame(exemplar_status_rows),
    RUN_DIR.joinpath("characterization_exemplar_status.csv"),
)
save_table(animal_means, RUN_DIR.joinpath("selected_animal_condition_means.csv"))
save_table(exemplars, RUN_DIR.joinpath("characterization_exemplars.csv"))
save_table(exemplar_scans, RUN_DIR.joinpath("exemplar_scan_values.csv"))
display(
    exemplars[["dataset", "order", "polarity", "rank", "regions", "sign_group", "D"]]
)
display(animal_means.head())


model_rows = []
for (dataset, order, polarity), scan_values in exemplar_scans.groupby(
    ["dataset", "order", "polarity"], sort=True
):
    model = smf.mixedlm(
        "omega ~ responsive + mean_fc", scan_values, groups=scan_values["animal"]
    )
    coefficients = pd.Series(np.nan, index=model.exog_names)
    standard_errors = pd.Series(np.nan, index=model.exog_names)
    random_variance = np.nan
    converged = False
    problems = []
    with warnings.catch_warnings(record=True) as fit_warnings:
        warnings.simplefilter("always")
        try:
            fit = model.fit(reml=False, method="lbfgs", maxiter=2_000)
            converged = bool(fit.converged)
            coefficients = fit.fe_params
            standard_errors = fit.bse_fe
            random_variance = float(fit.cov_re.iloc[0, 0])
            if not converged:
                problems.append("optimizer did not converge")
            if not np.isfinite(coefficients.to_numpy()).all():
                problems.append("non-finite coefficients")
            if not np.isfinite(standard_errors.to_numpy()).all():
                problems.append("non-finite standard errors")
            if not np.isfinite(random_variance) or random_variance <= 0:
                problems.append("non-positive or undefined random-intercept variance")
            fixed_covariance = fit.cov_params().loc[model.exog_names, model.exog_names].to_numpy()
            if (
                not np.isfinite(fixed_covariance).all()
                or np.any(np.linalg.eigvalsh(fixed_covariance) <= 0)
            ):
                problems.append("invalid fixed-effect covariance")
        except np.linalg.LinAlgError as error:
            problems.append(f"{type(error).__name__}: {error}")
    warning_messages = list(dict.fromkeys(
        f"{warning.category.__name__}: {warning.message}" for warning in fit_warnings
    ))
    valid_fit = not problems
    status = (
        "invalid: " + "; ".join(problems) if problems else
        "warning: inspect fit_warnings" if warning_messages else "ok"
    )
    if problems or warning_messages:
        logging.warning(
            "%s/n=%s/polarity=%s: descriptive MixedLM %s. %s",
            dataset, order, polarity, status, " | ".join(warning_messages),
        )
    for term in model.exog_names:
        model_rows.append(
            dict(
                dataset=dataset,
                order=order,
                polarity=polarity,
                term=term,
                coefficient=coefficients[term] if valid_fit else np.nan,
                standard_error=standard_errors[term] if valid_fit else np.nan,
                raw_coefficient=coefficients[term],
                raw_standard_error=standard_errors[term],
                random_intercept_variance=random_variance,
                converged=converged,
                valid_fit=valid_fit,
                status=status,
                fit_warnings=json.dumps(warning_messages),
                n_animals=scan_values["animal"].nunique(),
                n_scans=len(scan_values),
                inference="descriptive only; use stage-5 p-values",
            )
        )
    print(
        f"{dataset}, n={order}, polarity={polarity}: {status}; "
        f"converged={converged}; random variance={random_variance:.4g}",
        flush=True,
    )
    if valid_fit:
        display(pd.DataFrame({"coefficient": coefficients, "standard_error": standard_errors}))
    save_table(
        pd.DataFrame(model_rows), RUN_DIR.joinpath("descriptive_mixed_models.csv")
    )


for (dataset, order, polarity), scan_values in exemplar_scans.groupby(
    ["dataset", "order", "polarity"], sort=True
):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    means = (
        scan_values.groupby(["animal", "state", "responsive"])[["omega", "mean_fc"]]
        .mean()
        .reset_index()
    )
    for axis, measure, title in zip(
        axes, ("omega", "mean_fc"), ("Omega", "Mean Fisher-z FC")
    ):
        sns.violinplot(
            data=scan_values,
            x="responsive",
            y=measure,
            order=[0, 1],
            inner=None,
            cut=0,
            ax=axis,
        )
        sns.stripplot(
            data=means,
            x="responsive",
            y=measure,
            hue="animal",
            order=[0, 1],
            dodge=True,
            size=7,
            edgecolor="black",
            linewidth=0.4,
            ax=axis,
        )
        axis.set(title=title, xlabel="Class", ylabel=title)
        axis.set_xticks([0, 1], ["Non-responsive", "Responsive"])
    exemplar = exemplars.loc[
        (exemplars["dataset"] == dataset)
        & (exemplars["order"] == order)
        & (exemplars["polarity"] == polarity)
    ].iloc[0]
    fig.suptitle(
        f'{dataset}, n={order}, {exemplar["sign_group"]}, regions={exemplar["regions"]}, D={exemplar["D"]:.3f}'
    )
    fig.tight_layout()
    fig.savefig(
        RUN_DIR.joinpath(f"{dataset}_n{order}_polarity{polarity}_exemplar.png"), dpi=160
    )
    plt.close(fig)


def read_region_detail(dataset, code, order, polarity):
    context = f"{dataset}/relabeling={code}/order={order}/polarity={polarity}"
    path = RUN_DIR.joinpath(
        f"{unit_name(dataset, order, polarity, code)}_dissociation.csv"
    )
    if not path.is_file():
        raise FileNotFoundError(
            f"{context}/region=all: missing {path}; finish stages 3-5 first."
        )
    try:
        detail = pd.read_csv(path, float_precision="round_trip")
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as error:
        raise ValueError(f"{context}/region=all: invalid CSV {path}") from error
    required = {
        "regions",
        "D",
        "sign_group",
        "dataset",
        "relabeling",
        "order",
        "polarity",
    }
    if len(detail) != K or not required.issubset(detail.columns):
        raise ValueError(
            f"{context}/region=all: expected {K} rows and columns {sorted(required)} in {path}."
        )
    for column, expected in (
        ("dataset", dataset),
        ("relabeling", code),
        ("order", order),
        ("polarity", polarity),
    ):
        if not detail[column].eq(expected).all():
            raise ValueError(f"{context}/region=all: invalid {column} in {path}.")
    if not detail["sign_group"].isin(("synergistic", "redundant", "other")).all():
        raise ValueError(
            f"{context}/region=all: missing or invalid sign_group in {path}."
        )
    parsed = []
    for rank, value in enumerate(detail["regions"], start=1):
        try:
            regions = json.loads(value)
        except (TypeError, json.JSONDecodeError) as error:
            raise ValueError(
                f"{context}/region=unknown/rank={rank}: invalid regions in {path}."
            ) from error
        if (
            not isinstance(regions, list)
            or len(regions) != order
            or any(type(r) is not int or not 0 <= r < N_REGIONS for r in regions)
            or len(set(regions)) != order
        ):
            raise ValueError(
                f"{context}/region={regions}/rank={rank}: invalid n-plet in {path}."
            )
        parsed.append(regions)
    try:
        d = pd.to_numeric(detail["D"], errors="raise").to_numpy(dtype=float)
    except (ValueError, TypeError) as error:
        raise ValueError(f"{context}/region=all: invalid D in {path}.") from error
    bad = np.flatnonzero(~np.isfinite(d))
    if len(bad):
        raise ValueError(
            f"{context}/region={[parsed[i] for i in bad]}/rank={(bad + 1).tolist()}: undefined D."
        )
    return detail, np.asarray(parsed, dtype=int), d


for filename in ("exact_null_summary.csv", "exact_inference.csv"):
    path = RUN_DIR.joinpath(filename)
    if not path.is_file():
        raise FileNotFoundError(
            f"MA,DBS/relabeling=all/order=3-9/polarity=both/region=all: missing {path}; finish stage 5 first."
        )

region_rows = []
observed_region_sets = {}
for dataset in DATASETS:
    for order in ORDERS:
        for polarity in POLARITIES:
            code = relabeling_code(inputs[dataset]["positive_blocks"])
            detail, regions, d = read_region_detail(dataset, code, order, polarity)
            group = "synergistic" if polarity == -1 else "redundant"
            qualified = detail["sign_group"].eq(group).to_numpy()
            for subset, mask in (
                ("sign_qualified", qualified),
                ("dissociated", qualified & (d > 0)),
            ):
                selected = regions[mask]
                observed_region_sets[dataset, order, polarity, subset] = selected
                counts = np.bincount(selected.ravel(), minlength=N_REGIONS)
                frequencies = counts / K
                for region in range(N_REGIONS):
                    region_rows.append(
                        dict(
                            dataset=dataset,
                            order=order,
                            polarity=polarity,
                            sign_group=group,
                            subset=subset,
                            region=region,
                            count=counts[region],
                            candidates=len(selected),
                            frequency=frequencies[region],
                            denominator=K,
                            status="descriptive",
                        )
                    )
region_frequency = pd.DataFrame(region_rows)
save_table(region_frequency, RUN_DIR.joinpath("descriptive_region_frequency.csv"))
display(region_frequency.sort_values("frequency", ascending=False).head(20))


map_rows = []
for dataset in DATASETS:
    item = inputs[dataset]
    observed_code = relabeling_code(item["positive_blocks"])
    assignments = list(
        combinations(range(len(block_tables[dataset])), len(item["positive_blocks"]))
    )
    if (
        len(assignments) != {"MA": 165, "DBS": 35}[dataset]
        or item["positive_blocks"] not in assignments
    ):
        raise ValueError(
            f"{dataset}/relabeling=all/order=3-9/polarity=both/region=all: invalid exact relabelings."
        )
    observed_index = assignments.index(item["positive_blocks"])
    for order in ORDERS:
        for polarity in POLARITIES:
            group = "synergistic" if polarity == -1 else "redundant"
            null_values = np.empty((len(assignments), 2, N_REGIONS))
            for index, assignment in enumerate(assignments):
                code = relabeling_code(assignment)
                detail, regions, d = read_region_detail(dataset, code, order, polarity)
                qualified = detail["sign_group"].eq(group).to_numpy()
                for map_index, mask in enumerate((qualified, qualified & (d > 0))):
                    null_values[index, map_index] = (
                        np.bincount(regions[mask].ravel(), minlength=N_REGIONS) / K
                    )
            for map_index, map_name in enumerate(("B", "C")):
                observed = null_values[observed_index, map_index]
                null_mean = null_values[:, map_index].mean(axis=0)
                null_sd = null_values[:, map_index].std(axis=0, ddof=0)
                bad = np.flatnonzero(~np.isfinite(null_sd) | (null_sd == 0))
                if len(bad):
                    raise ValueError(
                        f"{dataset}/relabeling=all(including {observed_code})/order={order}/polarity={polarity}/region={bad.tolist()}/map={map_name}: zero or undefined null SD."
                    )
                z = (observed - null_mean) / null_sd
                bad = np.flatnonzero(~np.isfinite(z))
                if len(bad):
                    raise ValueError(
                        f"{dataset}/relabeling={observed_code}/order={order}/polarity={polarity}/region={bad.tolist()}/map={map_name}: undefined z."
                    )
                for region in range(N_REGIONS):
                    map_rows.append(
                        dict(
                            dataset=dataset,
                            map=map_name,
                            polarity=polarity,
                            order=f"n{order}",
                            region=region,
                            observed=observed[region],
                            null_mean=null_mean[region],
                            null_sd=null_sd[region],
                            z=z[region],
                            value=z[region],
                            normalization="orderwise_null",
                            status="descriptive",
                        )
                    )
            display(pd.DataFrame(map_rows[-2 * N_REGIONS :]).head())
order_region_values = pd.DataFrame(map_rows)
save_table(
    order_region_values, RUN_DIR.joinpath("descriptive_region_values_by_order.csv")
)
display(
    order_region_values.groupby(["dataset", "map", "polarity"])["z"].agg(["min", "max"])
)


node_rows = []
for dataset in DATASETS:
    item = inputs[dataset]
    code = relabeling_code(item["positive_blocks"])
    covariances = item["covariances"]
    variance = covariances.diagonal(dim1=-2, dim2=-1)
    for region in range(N_REGIONS):
        context = (
            f"{dataset}/relabeling={code}/order=pairwise/polarity=both/region={region}"
        )
        others = torch.arange(N_REGIONS, device=covariances.device) != region
        local = covariances[:, region, others]
        if (
            not bool(torch.isfinite(local).all())
            or not bool(torch.isfinite(variance).all())
            or not bool((variance > 0).all())
        ):
            raise ValueError(
                f"{context}: node strength requires finite covariances and positive variances."
            )
        correlation = local / (
            variance[:, region, None].sqrt() * variance[:, others].sqrt()
        )
        strength = correlation.clamp(-0.999999, 0.999999).atanh().mean(dim=1)
        if not bool(torch.isfinite(strength).all()):
            raise ValueError(f"{context}: undefined node strength.")
        d, _, _, _, _ = robust_separability(
            strength[None, :], item["labels"], item["weights"], context
        )
        for polarity in POLARITIES:
            node_rows.append(
                dict(
                    dataset=dataset,
                    map="A",
                    polarity=polarity,
                    order="all",
                    region=region,
                    observed=d.item(),
                    null_mean=None,
                    null_sd=None,
                    z=None,
                    value=d.item(),
                    normalization="not_applicable",
                    status="descriptive",
                )
            )
node_region_values = pd.DataFrame(node_rows)
display(node_region_values.head())


main_region_values = order_region_values.groupby(
    ["dataset", "map", "polarity", "region"], as_index=False
)[["observed", "null_mean", "null_sd", "z", "value"]].mean()
main_region_values = main_region_values.assign(
    order="all", normalization="mean_orderwise_statistics", status="descriptive"
)
summary_rows = []
for dataset in DATASETS:
    local = main_region_values.loc[
        (main_region_values["dataset"] == dataset) & (main_region_values["map"] == "C")
    ]
    by_polarity = local.pivot(index="region", columns="polarity", values="z").reindex(
        range(N_REGIONS)
    )
    summary = by_polarity[-1] - by_polarity[1]
    for region, value in summary.items():
        if not np.isfinite(value):
            raise ValueError(
                f"{dataset}/relabeling=observed/order=all/polarity=syn-minus-red/region={region}: undefined summary."
            )
        summary_rows.append(
            dict(
                dataset=dataset,
                map="summary",
                polarity=0,
                order="all",
                region=region,
                observed=None,
                null_mean=None,
                null_sd=None,
                z=value,
                value=value,
                normalization="difference_of_mean_z",
                status="descriptive",
            )
        )
region_values = pd.concat(
    [
        order_region_values,
        main_region_values,
        node_region_values,
        pd.DataFrame(summary_rows),
    ],
    ignore_index=True,
)
save_table(region_values, RUN_DIR.joinpath("descriptive_region_values.csv"))
display(region_values.groupby(["dataset", "map", "order"])["value"].agg(["min", "max"]))


def nplet_family_counts(regions, order):
    parents = list(range(len(regions)))
    sizes = [1] * len(regions)

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    owners = {}
    for index, candidate in enumerate(regions):
        for facet in combinations(sorted(candidate.tolist()), order - 1):
            if facet in owners:
                left, right = root(index), root(owners[facet])
                if left != right:
                    if sizes[left] < sizes[right]:
                        left, right = right, left
                    parents[right] = left
                    sizes[left] += sizes[right]
            else:
                owners[facet] = index
    family_sizes = [
        sizes[index] for index in range(len(regions)) if parents[index] == index
    ]
    return len(family_sizes), max(family_sizes) if family_sizes else 0


family_rows = []
for (dataset, order, polarity, subset), regions in observed_region_sets.items():
    n_families, largest = nplet_family_counts(regions, order)
    family_rows.append(
        dict(
            dataset=dataset,
            relabeling=relabeling_code(inputs[dataset]["positive_blocks"]),
            order=order,
            polarity=polarity,
            subset=subset,
            candidates=len(regions),
            n_families=n_families,
            largest_family=largest,
            status="descriptive",
        )
    )
family_counts = pd.DataFrame(family_rows)
save_table(family_counts, RUN_DIR.joinpath("descriptive_region_family_counts.csv"))
display(family_counts)

from scipy.stats import spearmanr
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

overlap_rows = []
scatter = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=("Redundant (+): descriptive", "Synergistic (-): descriptive"),
)
for column, polarity in enumerate((1, -1), start=1):
    local = main_region_values.loc[
        (main_region_values["map"] == "C")
        & (main_region_values["polarity"] == polarity)
    ]
    paired = local.pivot(index="region", columns="dataset", values="z").reindex(
        range(N_REGIONS)
    )
    context = f"MA,DBS/relabeling=observed/order=all/polarity={polarity}/region=all"
    if (
        not np.isfinite(paired[["MA", "DBS"]].to_numpy()).all()
        or (paired[["MA", "DBS"]].nunique() < 2).any()
    ):
        raise ValueError(f"{context}: Spearman correlation is undefined.")
    rho = float(spearmanr(paired["MA"], paired["DBS"]).statistic)
    if not np.isfinite(rho):
        raise ValueError(f"{context}: undefined Spearman correlation.")
    overlap_rows.append(
        dict(
            polarity=polarity,
            map="C",
            order="all",
            n_regions=N_REGIONS,
            spearman_rho=rho,
            status="descriptive",
        )
    )
    scatter.add_trace(
        go.Scatter(
            x=paired["MA"],
            y=paired["DBS"],
            mode="markers",
            text=[f"region {r}" for r in paired.index],
            name=f"rho={rho:.3f}",
        ),
        row=1,
        col=column,
    )
    scatter.update_xaxes(title_text="MA main map C z", row=1, col=column)
    scatter.update_yaxes(title_text="DBS main map C z", row=1, col=column)
overlap = pd.DataFrame(overlap_rows)
save_table(overlap, RUN_DIR.joinpath("descriptive_region_cross_dataset_overlap.csv"))
scatter.update_layout(
    title="Cross-dataset map C overlap: descriptive", width=1000, height=500
)
pio.write_image(
    scatter,
    str(RUN_DIR.joinpath("descriptive_region_cross_dataset_overlap.png")),
    scale=1.5,
)
display(overlap)


contrast_inference = inference.loc[
    inference["statistic"] == "synergy_minus_redundancy",
    ["dataset", "order", "p_exact", "p_fwer_orders", "status", "fwer_status"],
]
replication = observed_summary.merge(
    contrast_inference, on=["dataset", "order"], validate="one_to_one"
)
replication["scope"] = replication["dataset"].map(
    {"MA": "primary; few animals", "DBS": "replication; animal/state confounded"}
)
save_table(replication, RUN_DIR.joinpath("replication_summary.csv"))
display(
    replication[
        [
            "dataset",
            "order",
            "mean_D_synergy",
            "mean_D_redundancy",
            "synergy_minus_redundancy",
            "p_fwer_orders",
            "scope",
        ]
    ]
)

overlap_rows = []
for order in ORDERS:
    for polarity in POLARITIES:
        group = "synergistic" if polarity == -1 else "redundant"
        for subset in ("sign_qualified", "dissociated"):
            candidate_sets, region_sets = {}, {}
            for dataset in DATASETS:
                detail = observed_details[dataset, order, polarity]
                frame = detail.loc[detail["sign_group"] == group]
                if subset == "dissociated":
                    frame = frame.loc[frame["D"] > 0]
                tuples = {tuple(json.loads(value)) for value in frame["regions"]}
                candidate_sets[dataset] = tuples
                region_sets[dataset] = {
                    region for candidate in tuples for region in candidate
                }
            empty = any(not candidate_sets[dataset] for dataset in DATASETS)
            if empty:
                print(
                    f"n={order}/{group}/{subset}: overlap undefined because a dataset has no candidates."
                )
                region_jaccard = candidate_jaccard = np.nan
            else:
                region_jaccard = len(region_sets["MA"] & region_sets["DBS"]) / len(
                    region_sets["MA"] | region_sets["DBS"]
                )
                candidate_jaccard = len(
                    candidate_sets["MA"] & candidate_sets["DBS"]
                ) / len(candidate_sets["MA"] | candidate_sets["DBS"])
            overlap_rows.append(
                dict(
                    order=order,
                    polarity=polarity,
                    sign_group=group,
                    subset=subset,
                    MA_candidates=len(candidate_sets["MA"]),
                    DBS_candidates=len(candidate_sets["DBS"]),
                    region_jaccard=region_jaccard,
                    nplet_jaccard=candidate_jaccard,
                    status="undefined: empty subset" if empty else "descriptive",
                )
            )
regional_overlap = pd.DataFrame(overlap_rows)
save_table(regional_overlap, RUN_DIR.joinpath("MA_DBS_descriptive_overlap.csv"))
display(regional_overlap)


projection_pieces = []
for state in ("ts_on_3V", "ts_on_5V"):
    covariances = np.asarray(all_covariances["DBS"][state], dtype=np.float64)
    scans = metadata.loc[
        (metadata["dataset"] == "DBS") & (metadata["state"] == state)
    ].copy()
    scans = scans.sort_values("scan_index").reset_index(drop=True)
    if (
        scans[["animal", "session", "run"]].isna().any().any()
        or scans[["animal", "session", "run"]]
        .apply(lambda col: col.astype(str).str.strip().eq(""))
        .any()
        .any()
        or not np.array_equal(scans["scan_index"], np.arange(len(covariances)))
    ):
        raise ValueError(f"DBS/{state}: incomplete projection metadata.")
    if (
        covariances.ndim != 3
        or covariances.shape[1:] != (N_REGIONS, N_REGIONS)
        or not np.isfinite(covariances).all()
        or not np.allclose(
            covariances, covariances.swapaxes(-1, -2), rtol=1e-8, atol=1e-10
        )
        or np.any(np.linalg.eigvalsh(covariances) <= 0)
    ):
        raise ValueError(f"DBS/{state}: invalid projection covariances.")
    tensor = torch.as_tensor(covariances, dtype=torch.float64, device=DEVICE)
    for _, exemplar in exemplars.loc[exemplars["dataset"] == "DBS"].iterrows():
        regions = np.array([json.loads(exemplar["regions"])], dtype=np.int16)
        omega, mean_fc, _ = candidate_measures(tensor, regions)
        projection = scans.assign(
            order=int(exemplar["order"]),
            polarity=int(exemplar["polarity"]),
            regions=exemplar["regions"],
            omega=omega[0].cpu().numpy(),
            mean_fc=mean_fc[0].cpu().numpy(),
            scope="excluded stimulation projection; descriptive only",
        )
        projection_pieces.append(projection)
stimulation_projections = (
    pd.concat(projection_pieces, ignore_index=True)
    if projection_pieces else
    pd.DataFrame(columns=[
        *metadata.columns, "order", "polarity", "regions", "omega", "mean_fc", "scope",
    ])
)
if not projection_pieces:
    logging.warning("DBS stimulation projections: no observed sign-qualified exemplars.")
save_table(
    stimulation_projections,
    RUN_DIR.joinpath("DBS_stimulation_exemplar_projections.csv"),
)
display(
    stimulation_projections.groupby(["state", "order", "polarity"]).agg(
        scans=("scan_index", "size"),
        animals=("animal", "nunique"),
        omega=("omega", "mean"),
        mean_fc=("mean_fc", "mean"),
    )
)
print(f"Completed stages 0-7. Outputs are in {RUN_DIR}")
