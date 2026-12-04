"""Training-only animal-held-out selection and symmetric pairwise baselines."""

from dataclasses import dataclass
from itertools import combinations, islice
import hashlib
import json
import logging
import math
import os
from pathlib import Path
from typing import Iterator, Mapping, Sequence
from uuid import uuid4

import numpy as np
import pandas as pd
import torch
from thoi.measures.gaussian_copula import nplets_measures
from tqdm.auto import tqdm

from .states import NONRESPONSIVE_STATES, RESPONSIVE_STATES
from .thoi_utils import simulated_annealing_parallel
from .utils import pairwise_fisher_z


@dataclass(frozen=True)
class SearchSettings:
    """LOAO budget; the default temperature is calibrated for AUC only."""

    restarts: int = 100
    iterations: int = 10000
    early_stop: int = 1000
    temperature: float = 0.05
    cooling: float = 0.99
    batch_size: int = 2048
    seed: int = 2026

    def __post_init__(self):
        counts = (self.restarts, self.iterations, self.early_stop, self.batch_size)
        if any(not isinstance(value, int) or value < 1 for value in counts):
            raise ValueError("Search counts must be positive integers.")
        if not np.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("Temperature must be finite and positive.")
        if not np.isfinite(self.cooling) or not 0 < self.cooling <= 1:
            raise ValueError("Cooling must be in (0, 1].")
        if not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("Seed must be a nonnegative integer.")


@dataclass(frozen=True)
class Selection:
    nplet: tuple[int, ...]
    training_auc: float
    method: str
    seed: int
    n_admissible: int | None = None
    n_candidates: int | None = None
    n_tied: int = 1
    train_median_R: float = math.nan
    train_median_NR: float = math.nan
    admissible_restarts: int | None = None
    training_objective: str = "auc"
    selection_score: float = math.nan


@dataclass
class LOAOResult:
    predictions: pd.DataFrame
    selections: pd.DataFrame
    metrics: pd.DataFrame
    stability: pd.DataFrame
    region_frequency: pd.DataFrame
    sessions: pd.DataFrame
    fits: pd.DataFrame


@dataclass
class SynergyLOAOResult:
    selections: pd.DataFrame
    predictions: pd.DataFrame
    fits: pd.DataFrame
    pooled: pd.DataFrame
    animal: pd.DataFrame
    animal_summary: pd.DataFrame


def _atomic_write_json(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary_path.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _json_compatible(value: object) -> object:
    if isinstance(value, np.generic):
        return _json_compatible(value.item())
    if isinstance(value, np.ndarray):
        return _json_compatible(value.tolist())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(key): _json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_compatible(item) for item in value]
    return value




def _metadata_sha256_variants(path: str | Path) -> tuple[str, ...]:
    content = Path(path).read_bytes()
    normalized = content.replace(b"\r\n", b"\n")
    return tuple(dict.fromkeys(
        hashlib.sha256(value).hexdigest()
        for value in (normalized, normalized.replace(b"\n", b"\r\n"), content)
    ))










class LOAOCheckpointStore:
    """Persist completed fold/order/measure units for safe resume."""

    def __init__(
        self, directory: str | Path, manifest: Mapping[str, object],
        *, metadata_path: str | Path | None = None,
    ):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.manifest = dict(manifest)
        manifest_path = self.directory / "manifest.json"
        if manifest_path.exists():
            saved_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if saved_manifest != self.manifest:
                raise ValueError(
                    f"Checkpoint manifest mismatch in {self.directory}; "
                    "use a directory for the matching inputs and settings."
                )
        else:
            _atomic_write_json(manifest_path, self.manifest)
        self._compatible_directories: list[Path] = []
        if metadata_path is not None:
            metadata_hashes = _metadata_sha256_variants(metadata_path)
            inputs = self.manifest.get("inputs")
            if not isinstance(inputs, dict) or inputs.get("metadata_sha256") not in metadata_hashes:
                raise ValueError("Current metadata does not match the checkpoint manifest.")
            for candidate in sorted(self.directory.parent.glob("*/manifest.json")):
                if candidate.parent == self.directory:
                    continue
                saved = json.loads(candidate.read_text(encoding="utf-8"))
                if not isinstance(saved, dict):
                    raise ValueError(f"Invalid checkpoint manifest: {candidate}")
                saved_inputs = saved.get("inputs")
                if not isinstance(saved_inputs, dict):
                    continue
                if saved_inputs.get("metadata_sha256") not in metadata_hashes:
                    continue
                equivalent = dict(saved, inputs=dict(
                    saved_inputs, metadata_sha256=inputs["metadata_sha256"],
                ))
                if equivalent == self.manifest:
                    self._compatible_directories.append(candidate.parent)

    @staticmethod
    def _unit(
        strategy: str, dataset: str, animal: str, order: int, measure: str,
    ) -> dict[str, object]:
        return {
            "strategy": strategy,
            "dataset": dataset,
            "held_out_animal": str(animal),
            "order": order,
            "measure": measure,
        }

    def _path_for(self, unit: Mapping[str, object]) -> Path:
        encoded = json.dumps(unit, sort_keys=True, separators=(",", ":")).encode("utf-8")
        digest = hashlib.sha256(encoded).hexdigest()
        return self.directory / f"task-{digest}.json"

    def load(
        self, strategy: str, dataset: str, animal: str, order: int, measure: str,
    ) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]] | None:
        unit = self._unit(strategy, dataset, animal, order, measure)
        destination = self._path_for(unit)
        path = destination
        if not path.exists():
            for directory in self._compatible_directories:
                candidate = directory / destination.name
                if candidate.exists():
                    path = candidate
                    break
            else:
                return None
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("status") != "complete":
            raise ValueError(f"Incomplete or invalid LOAO checkpoint: {path}")
        if payload.get("unit") != unit:
            raise ValueError(f"LOAO checkpoint identity mismatch: {path}")
        records = []
        for name in ("predictions", "selections", "fits"):
            table = payload.get(name)
            if not isinstance(table, list) or any(not isinstance(row, dict) for row in table):
                raise ValueError(f"Invalid {name} table in LOAO checkpoint: {path}")
            records.append([dict(row) for row in table])
        if path != destination:
            _atomic_write_json(destination, payload)
            logging.getLogger(__name__).warning(
                "Reused checkpoint from line-ending-equivalent metadata: %s -> %s",
                path, destination,
            )
        return records[0], records[1], records[2]

    def save(
        self,
        strategy: str,
        dataset: str,
        animal: str,
        order: int,
        measure: str,
        predictions: Sequence[Mapping[str, object]],
        selections: Sequence[Mapping[str, object]],
        fits: Sequence[Mapping[str, object]],
    ) -> Path:
        unit = self._unit(strategy, dataset, animal, order, measure)
        payload = {
            "status": "complete",
            "unit": unit,
            "predictions": _json_compatible(pd.DataFrame(predictions).to_dict(orient="records")),
            "selections": _json_compatible(pd.DataFrame(selections).to_dict(orient="records")),
            "fits": _json_compatible(pd.DataFrame(fits).to_dict(orient="records")),
        }
        path = self._path_for(unit)
        _atomic_write_json(path, payload)
        return path


def load_classification_data(
    covariances: Mapping[str, Mapping[str, np.ndarray]],
    metadata: pd.DataFrame,
    dataset: str,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Align classification scans to metadata; never infer animal from scan order."""
    if dataset not in RESPONSIVE_STATES:
        raise ValueError(f"Unknown dataset: {dataset}")
    required = {"dataset", "state", "scan_index", "animal", "session", "run"}
    if not required.issubset(metadata.columns):
        raise ValueError(f"Metadata requires columns {sorted(required)}.")
    states = RESPONSIVE_STATES[dataset] + NONRESPONSIVE_STATES[dataset]
    frame = metadata.loc[
        (metadata["dataset"] == dataset) & metadata["state"].isin(states)
    ].copy()
    if frame.empty or frame[list(required)].isna().any().any():
        raise ValueError(f"{dataset}: missing scan metadata or identities.")
    for column in ("animal", "session", "run"):
        frame[column] = frame[column].astype(str)
        if frame[column].str.strip().eq("").any():
            raise ValueError(f"{dataset}: blank {column}.")
    indices = pd.to_numeric(frame["scan_index"], errors="raise")
    if not np.isfinite(indices).all() or (indices < 0).any() or (indices % 1 != 0).any():
        raise ValueError("Scan indices must be nonnegative integers.")
    frame["scan_index"] = indices.astype(int)
    if frame.duplicated(["state", "scan_index"]).any():
        raise ValueError(f"{dataset}: duplicate state/scan indices.")
    arrays, rows = [], []
    for state in states:
        scans = np.asarray(covariances[dataset][state], dtype=np.float64)
        state_rows = frame.loc[frame["state"] == state].sort_values("scan_index")
        if not np.array_equal(state_rows["scan_index"], np.arange(len(scans))):
            raise ValueError(f"{dataset}/{state}: metadata scan counts/indices mismatch.")
        arrays.append(scans)
        rows.append(state_rows)
    X = np.concatenate(arrays)
    if X.ndim != 3 or X.shape[1] != X.shape[2] or not np.isfinite(X).all():
        raise ValueError("Covariances must be finite (scans, regions, regions) arrays.")
    if not np.allclose(X, X.swapaxes(-1, -2), rtol=1e-8, atol=1e-10):
        raise ValueError("Covariance matrices must be symmetric.")
    if np.any(np.linalg.eigvalsh(X) <= 0):
        raise ValueError("Covariance matrices must be positive definite.")
    frame = pd.concat(rows, ignore_index=True)
    frame["responsive"] = frame["state"].isin(RESPONSIVE_STATES[dataset]).astype(int)
    return X, frame


def animal_balanced_weights(labels: np.ndarray, animals: Sequence[str]) -> np.ndarray:
    """Each class has total weight one; each animal is equal within its class."""
    y = np.asarray(labels)
    a = np.asarray(animals)
    if y.ndim != 1 or a.shape != y.shape or not len(y) or not np.isin(y, [0, 1]).all():
        raise ValueError("Aligned, nonempty binary labels and animal IDs are required.")
    if pd.isna(a).any() or any(not str(value).strip() for value in a):
        raise ValueError("Animal IDs cannot be missing or blank.")
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Both classes are required for balanced weighting.")
    weights = np.empty(len(y), dtype=float)
    for label in (0, 1):
        animals_in_class, counts = np.unique(a[y == label], return_counts=True)
        for animal, count in zip(animals_in_class, counts):
            weights[(y == label) & (a == animal)] = 1 / (len(counts) * count)
    return weights


def loao_folds(metadata: pd.DataFrame) -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
    """One excluded animal per fold, allowing one-class held-out sets."""
    for animal in sorted(metadata["animal"].unique()):
        test = np.flatnonzero(metadata["animal"].to_numpy() == animal)
        train = np.flatnonzero(metadata["animal"].to_numpy() != animal)
        if set(metadata.iloc[train]["responsive"].unique()) != {0, 1}:
            raise ValueError(f"Holding out {animal} leaves one-class training data.")
        yield animal, train, test


@torch.no_grad()
def weighted_roc_auc(
    scores: torch.Tensor, labels: torch.Tensor, weights: torch.Tensor,
) -> torch.Tensor:
    """Batched rank AUC, (candidates, scans), with exact half-credit ties."""
    if scores.ndim != 2 or labels.shape != (scores.shape[1],) or weights.shape != labels.shape:
        raise ValueError("Expected scores (candidates, scans) and aligned labels/weights.")
    if not torch.isfinite(scores).all() or not torch.isfinite(weights).all():
        raise ValueError("AUC scores and weights must be finite.")
    if torch.any(weights <= 0) or not torch.all((labels == 0) | (labels == 1)):
        raise ValueError("AUC needs binary labels and strictly positive weights.")
    positive = labels == 1
    positive_total, negative_total = weights[positive].sum(), weights[~positive].sum()
    if positive_total <= 0 or negative_total <= 0:
        raise ValueError("AUC needs both classes.")
    values, indices = scores.sort(dim=1, stable=True)
    ordered_weights = weights[indices]
    ordered_positive = positive[indices]
    neg = ordered_weights * (~ordered_positive)
    pos = ordered_weights * ordered_positive
    starts = torch.ones_like(values, dtype=torch.bool)
    starts[:, 1:] = values[:, 1:] != values[:, :-1]
    groups = starts.to(torch.long).cumsum(dim=1) - 1
    group_neg = torch.zeros_like(values).scatter_add_(1, groups, neg)
    credit = group_neg.cumsum(dim=1) - 0.5 * group_neg
    return (pos * credit.gather(1, groups)).sum(dim=1) / (positive_total * negative_total)


@torch.no_grad()
def weighted_median_by_candidate(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Return each row's smallest value reaching half the total positive weight."""
    if values.ndim != 2 or weights.shape != (values.shape[1],) or values.shape[1] == 0:
        raise ValueError("Expected values (candidates, scans) and aligned scan weights.")
    if not torch.isfinite(values).all() or not torch.isfinite(weights).all():
        raise ValueError("Weighted-median values and weights must be finite.")
    if torch.any(weights <= 0):
        raise ValueError("Weighted-median weights must be strictly positive.")
    ordered, indices = values.sort(dim=1, stable=True)
    ordered_weights = weights[indices]
    reached = ordered_weights.cumsum(dim=1) >= weights.sum() / 2
    positions = reached.to(torch.int64).argmax(dim=1, keepdim=True)
    return ordered.gather(1, positions).squeeze(1)


MEASURES = ("omega", "omega_norm", "fc")
OBJECTIVES = ("auc", "anova_d", "logistic")


def _validate_objective(objective: str) -> str:
    if objective not in OBJECTIVES:
        raise ValueError(f"Objective must be one of {OBJECTIVES}; got {objective!r}.")
    return objective


@torch.no_grad()
def measure_values(
    covariances: torch.Tensor, candidates: torch.Tensor, measure: str, batch_size: int,
) -> torch.Tensor:
    """Return (candidates, scans) values: raw O, normalized O/S, or mean Fisher-z FC."""
    if measure == "fc":
        return pairwise_fisher_z(covariances, candidates).mean(dim=-1)
    if measure not in MEASURES:
        raise ValueError(f"Measure must be one of {MEASURES}.")
    values = nplets_measures(
        covariances, nplets=candidates, covmat_precomputed=True, T=None,
        device=covariances.device, batch_size=batch_size, verbose=logging.ERROR,
    )
    if measure == "omega":
        return values[..., 2]
    # S = TC + DTC >= |O|, so O/S lies in [-1, 1] and removes overall dependence strength.
    return values[..., 2] / values[..., 3]


class TrainingObjective:
    """A candidate is scored jointly across training scans, never scan pairs."""

    def __init__(
        self, covariances: np.ndarray, labels: np.ndarray, animals: Sequence[str],
        measure: str, device: str | torch.device, batch_size: int,
        synergy_rule: bool = False,
        objective: str = "auc",
        error_context: str = "",
    ):
        if measure not in MEASURES:
            raise ValueError(f"Measure must be one of {MEASURES}.")
        if synergy_rule and measure != "omega":
            raise ValueError("The synergy rule applies only to raw Omega.")
        self.objective = _validate_objective(objective)
        if synergy_rule and objective != "auc":
            raise ValueError("The synergy rule requires the AUC objective.")
        self.covariances = torch.as_tensor(covariances, dtype=torch.float64, device=device)
        self.labels = torch.as_tensor(labels, dtype=torch.long, device=device)
        self.weights = torch.as_tensor(
            animal_balanced_weights(labels, animals), dtype=torch.float64, device=device,
        )
        self.measure = measure
        self.batch_size = batch_size
        self.synergy_rule = synergy_rule
        self.error_context = error_context

    def _require(
        self, valid: torch.Tensor, message: str, polarity: int,
    ) -> None:
        if not bool(valid.all()):
            indices = (~valid).nonzero(as_tuple=True)[0][:10].cpu().tolist()
            raise ValueError(
                f"{self.error_context} measure={self.measure} "
                f"objective={self.objective} polarity={polarity:+d}: "
                f"{message}; candidate batch indices={indices}"
            )

    @torch.no_grad()
    def _logistic_scores(self, values: torch.Tensor, polarity: int) -> torch.Tensor:
        """Batched float64 Newton fits with a nonnegative standardized slope."""
        weights = self.weights
        mean = (values * weights).sum(dim=1) / weights.sum()
        centered = values - mean[:, None]
        correction = (centered * weights).sum(dim=1)
        variance = (
            (centered.square() * weights).sum(dim=1) - correction.square() / weights.sum()
        ) / weights.sum()
        self._require(
            torch.isfinite(variance) & (variance > 0),
            "Zero or non-finite weighted training variance", polarity,
        )
        # Match StandardScaler's numerical-constant handling, without accepting zero variance.
        eps = torch.finfo(values.dtype).eps
        upper_bound = weights.sum() * eps * variance + (weights.sum() * mean * eps).square()
        scale = torch.where(variance <= upper_bound, torch.ones_like(variance), variance.sqrt())
        feature = polarity * centered / scale[:, None]
        self._require(torch.isfinite(feature).all(dim=1), "Non-finite standardized feature", polarity)
        prior = (weights * self.labels).sum() / weights.sum()
        beta = torch.zeros_like(mean)
        intercept = torch.full_like(mean, torch.logit(prior).item())
        boundary_gradient = (weights * (prior - self.labels) * feature).sum(dim=1)
        # Convexity makes the intercept-only KKT solution exact for this direction.
        boundary = boundary_gradient >= 0
        tolerance = 1e-10
        converged = boundary.clone()

        def loss(slope: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
            logits = slope[:, None] * feature + offset[:, None]
            return 0.5 * slope.square() + (
                weights * (torch.nn.functional.softplus(logits) - self.labels * logits)
            ).sum(dim=1)

        for _ in range(100):
            probability = torch.sigmoid(beta[:, None] * feature + intercept[:, None])
            residual = weights * (probability - self.labels)
            gradient_beta = beta + (residual * feature).sum(dim=1)
            gradient_intercept = residual.sum(dim=1)
            converged |= (
                torch.maximum(gradient_beta.abs(), gradient_intercept.abs()) <= tolerance
            )
            if bool(converged.all()):
                break
            active = ~converged
            curvature = weights * probability * (1 - probability)
            h_bb = 1 + (curvature * feature.square()).sum(dim=1)
            h_bi = (curvature * feature).sum(dim=1)
            h_ii = curvature.sum(dim=1)
            determinant = h_bb * h_ii - h_bi.square()
            self._require(
                ~active | (torch.isfinite(determinant) & (determinant > 0)),
                "Singular or non-finite logistic Hessian", polarity,
            )
            safe_determinant = torch.where(active, determinant, torch.ones_like(determinant))
            step_beta = torch.where(
                active, (h_ii * gradient_beta - h_bi * gradient_intercept) / safe_determinant, 0,
            )
            step_intercept = torch.where(
                active, (h_bb * gradient_intercept - h_bi * gradient_beta) / safe_determinant, 0,
            )
            descent = gradient_beta * step_beta + gradient_intercept * step_intercept
            self._require(
                ~active | (torch.isfinite(descent) & (descent > 0)),
                "Invalid logistic Newton direction", polarity,
            )
            current_loss = loss(beta, intercept)
            rate = torch.ones_like(beta)
            accepted = ~active
            for _ in range(50):
                proposed_beta = beta - rate * step_beta
                proposed_intercept = intercept - rate * step_intercept
                proposed_loss = loss(proposed_beta, proposed_intercept)
                accepted |= (
                    (proposed_beta >= 0) & torch.isfinite(proposed_loss)
                    & (proposed_loss <= current_loss - 1e-4 * rate * descent
                       + 8 * torch.finfo(values.dtype).eps * (1 + current_loss.abs()))
                )
                if bool(accepted.all()):
                    break
                rate = torch.where(accepted, rate, rate * 0.5)
            self._require(accepted, "Logistic Newton line search failed", polarity)
            beta = torch.where(active, proposed_beta, beta)
            intercept = torch.where(active, proposed_intercept, intercept)

        probability = torch.sigmoid(beta[:, None] * feature + intercept[:, None])
        residual = weights * (probability - self.labels)
        final_gradient = torch.maximum(
            (beta + (residual * feature).sum(dim=1)).abs(), residual.sum(dim=1).abs(),
        )
        self._require(
            boundary | (torch.isfinite(final_gradient) & (final_gradient <= tolerance)),
            "Logistic fit did not converge within 100 Newton iterations (tolerance=1e-10)",
            polarity,
        )
        return -loss(beta, intercept)

    @torch.no_grad()
    def values(self, candidates: torch.Tensor) -> torch.Tensor:
        return measure_values(self.covariances, candidates, self.measure, self.batch_size)

    @torch.no_grad()
    def score_with_admissibility(
        self, candidates: torch.Tensor, polarity: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the configured score and the training-awake synergy admissibility mask."""
        return self.score_values(self.values(candidates), polarity)

    @torch.no_grad()
    def score_values(
        self, values: torch.Tensor, polarity: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Score measured candidates and apply the optional synergy admissibility rule."""
        if polarity not in (-1, 1):
            raise ValueError("Polarity must be +1 or -1.")
        if values.ndim != 2 or values.shape[1] != len(self.labels):
            raise ValueError("Candidate values must have shape (candidates, training scans).")
        if self.objective == "auc":
            auc = weighted_roc_auc(polarity * values, self.labels, self.weights)
        else:
            self._require(torch.isfinite(values).all(dim=1), "Non-finite training scalar", polarity)
            if self.objective == "anova_d":
                moments = []
                for label in (0, 1):
                    mask = self.labels == label
                    weights = self.weights[mask] / self.weights[mask].sum()
                    class_values = values[:, mask]
                    mean = (class_values * weights).sum(dim=1)
                    variance = ((class_values - mean[:, None]).square() * weights).sum(dim=1)
                    moments.append((mean, variance))
                (mean_nr, variance_nr), (mean_r, variance_r) = moments
                denominator = ((variance_r + variance_nr) / 2).sqrt()
                self._require(
                    torch.isfinite(denominator) & (denominator > 0),
                    "Zero or non-finite pooled within-class standard deviation", polarity,
                )
                auc = polarity * (mean_r - mean_nr) / denominator
            else:
                auc = self._logistic_scores(values.to(torch.float64), polarity)
            self._require(torch.isfinite(auc), "Non-finite selection score", polarity)
        if not self.synergy_rule:
            return auc, torch.ones_like(auc, dtype=torch.bool)
        responsive = self.labels == 1
        medians = weighted_median_by_candidate(values[:, responsive], self.weights[responsive])
        return auc, medians < 0

    def __call__(self, candidates: torch.Tensor, polarity: int = 1) -> torch.Tensor:
        if polarity not in (-1, 1):
            raise ValueError("Polarity must be +1 or -1.")
        if self.objective == "auc":
            return weighted_roc_auc(polarity * self.values(candidates), self.labels, self.weights)
        return self.score_values(self.values(candidates), polarity)[0]

    @torch.no_grad()
    def polarity_scores(self, candidates: torch.Tensor) -> dict[int, torch.Tensor]:
        values = self.values(candidates)
        if self.objective == "auc":
            auc = weighted_roc_auc(values, self.labels, self.weights)
            return {1: auc, -1: 1 - auc}
        return {polarity: self.score_values(values, polarity)[0] for polarity in (1, -1)}

    @torch.no_grad()
    def training_auc(self, nplet: tuple[int, ...], polarity: int) -> float:
        candidates = torch.tensor([nplet], dtype=torch.long, device=self.covariances.device)
        values = self.values(candidates)
        self._require(torch.isfinite(values).all(dim=1), "Non-finite training scalar", polarity)
        return float(weighted_roc_auc(
            polarity * values, self.labels, self.weights,
        )[0].item())

    @torch.no_grad()
    def synergy_annealing_score(self, candidates: torch.Tensor) -> torch.Tensor:
        """Score -Omega by AUC and keep inadmissible candidates below the valid range."""
        if not self.synergy_rule:
            raise ValueError("Synergy annealing requires synergy_rule=True.")
        auc, admissible = self.score_with_admissibility(candidates, polarity=-1)
        return auc - (~admissible).to(auc.dtype) * 2

    @torch.no_grad()
    def free_direction_fc_score(self, candidates: torch.Tensor) -> torch.Tensor:
        """Return the better of the two weighted AUC directions for mean FC."""
        if self.measure != "fc":
            raise ValueError("Free-direction FC scoring requires measure='fc'.")
        auc = self(candidates, polarity=1)
        return torch.maximum(auc, 1 - auc)

    @torch.no_grad()
    def class_medians(self, candidates: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return candidate-wise weighted medians in responsive and non-responsive scans."""
        values = self.values(candidates)
        responsive = self.labels == 1
        nonresponsive = self.labels == 0
        return (
            weighted_median_by_candidate(values[:, responsive], self.weights[responsive]),
            weighted_median_by_candidate(values[:, nonresponsive], self.weights[nonresponsive]),
        )


def candidate_batches(n_regions: int, order: int, batch_size: int) -> Iterator[list[tuple[int, ...]]]:
    if not 2 <= order <= n_regions or batch_size < 1:
        raise ValueError("Require 2 <= order <= regions and positive batch size.")
    iterator = combinations(range(n_regions), order)
    while batch := list(islice(iterator, batch_size)):
        yield batch


def _update_best(
    best: dict[int, Selection],
    candidates: torch.Tensor,
    polarity_scores: Mapping[int, torch.Tensor],
    method: str,
    seed: int,
    training: TrainingObjective,
) -> None:
    for polarity, scores in polarity_scores.items():
        index = int(scores.argmax().item())
        nplet = tuple(candidates[index].tolist())
        score = float(scores[index].item())
        previous = best.get(polarity)
        if previous is None or score > previous.selection_score:
            auc = score if training.objective == "auc" else training.training_auc(nplet, polarity)
            best[polarity] = Selection(
                nplet, auc, method, seed,
                training_objective=training.objective, selection_score=score,
            )


def exhaustive_search(
    training: TrainingObjective, order: int, batch_size: int = 2048,
    seed: int = 2026, objective: str = "auc",
) -> dict[int, Selection]:
    """Evaluate every n-plet at orders 3-5, in GPU-sized candidate batches."""
    if _validate_objective(objective) != training.objective:
        raise ValueError("Search objective must match TrainingObjective.objective.")
    device = training.covariances.device
    n_regions = training.covariances.shape[-1]
    best: dict[int, Selection] = {}
    with tqdm(
        total=math.comb(n_regions, order),
        desc=f"Exhaustive n={order} | {training.measure}",
        unit="candidate",
        unit_scale=True,
    ) as progress:
        for batch in candidate_batches(n_regions, order, batch_size):
            candidates = torch.tensor(batch, dtype=torch.long, device=device)
            _update_best(
                best, candidates, training.polarity_scores(candidates),
                "exhaustive", seed, training,
            )
            progress.update(len(batch))
    return best


def simulated_annealing_search(
    training: TrainingObjective, order: int, settings: SearchSettings,
    seed: int, objective: str = "auc",
) -> dict[int, Selection]:
    """Search orders 6-9 with the shared THOI-derived annealer."""
    if _validate_objective(objective) != training.objective:
        raise ValueError("Search objective must match TrainingObjective.objective.")
    device = training.covariances.device
    cuda_devices = (
        [device.index if device.index is not None else torch.cuda.current_device()]
        if device.type == "cuda" else []
    )
    best = {}
    for polarity in (1, -1):
        direction_seed = seed + int(polarity == -1)
        with torch.random.fork_rng(devices=cuda_devices):
            torch.random.default_generator.manual_seed(direction_seed)
            if device.type == "cuda":
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(direction_seed)
            solutions, scores = simulated_annealing_parallel(
                training.covariances, order=order, covmat_precomputed=True,
                repeat=settings.restarts, batch_size=settings.batch_size, device=device,
                max_iterations=settings.iterations, early_stop=settings.early_stop,
                initial_temp=settings.temperature, cooling_rate=settings.cooling,
                largest=True, verbose=logging.WARNING,
                candidate_score=lambda candidates: training(candidates, polarity),
                progress_label=(
                    f"Annealing n={order} | {training.measure} | polarity={polarity:+d}"
                ),
            )
        candidates = solutions[:, 0].sort(dim=-1).values
        score = scores[:, 0]
        maximum = score.max()
        tied = candidates[score == maximum].cpu().tolist()
        nplet = min(tuple(row) for row in tied)
        score = float(maximum.item())
        auc = score if objective == "auc" else training.training_auc(nplet, polarity)
        best[polarity] = Selection(
            nplet, auc, "annealing", direction_seed,
            training_objective=objective, selection_score=score,
        )
    return best
















































FEATURE_SETS = {
    "omega": ("omega", "hoi_vector", "omega_gradient"),
    "omega_norm": ("omega", "hoi_vector", "omega_gradient"),
    "fc": ("fc_mean", "fc_vector"),
}


@dataclass
class FeatureEvaluation:
    predictions: pd.DataFrame
    fits: pd.DataFrame
    pooled: pd.DataFrame
    animal: pd.DataFrame
    animal_summary: pd.DataFrame


























