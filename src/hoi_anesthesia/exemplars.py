from math import comb
import numpy as np
import torch
from thoi.measures.gaussian_copula import _generate_nplets_covmants
from thoi.measures.utils import (_all_min_1_ids, _get_single_exclusion_covmats, _multivariate_gaussian_entropy, _univariate_gaussian_entropy)

@torch.no_grad()
def omega_only(scans, candidates, batch_size=512):
    order = candidates.shape[1]
    all_minus_one = _all_min_1_ids(order, device=scans.device)
    result = torch.empty((len(candidates), len(scans)), dtype=scans.dtype, device=scans.device)
    for start in range(0, len(candidates), batch_size):
        batch = candidates[start:start + batch_size]
        sub = _generate_nplets_covmants(scans, batch).reshape(-1, order, order)
        system_entropy = _multivariate_gaussian_entropy(sub, order)
        marginal = _univariate_gaussian_entropy(torch.diagonal(sub, dim1=-2, dim2=-1))
        excluded = _get_single_exclusion_covmats(sub, all_minus_one)
        excluded_entropy = _multivariate_gaussian_entropy(excluded, order - 1)
        tc = marginal.sum(dim=1) - system_entropy
        dtc = excluded_entropy.sum(dim=1) - (order - 1) * system_entropy
        result[start:start + len(batch)] = (tc - dtc).reshape(len(batch), len(scans))
    return result


def weighted_median(values, weights):
    ordered, indices = values.sort(dim=1, stable=True)
    cumulative = weights[indices].cumsum(dim=1)
    # Treat floating-point roundoff at exactly half the weight as a tie.
    tolerance = 8 * torch.finfo(weights.dtype).eps * len(weights) * weights.sum()
    location = (cumulative >= weights.sum() / 2 - tolerance).to(torch.int64).argmax(dim=1)
    return ordered.gather(1, location[:, None]).squeeze(1)


def decode_combination_ranks(ranks, order, n_regions=82):
    table = np.zeros((n_regions + 1, order + 1), dtype=np.int64)
    for n in range(n_regions + 1):
        for k in range(min(n, order) + 1):
            table[n, k] = comb(n, k)
    remainder = ranks.copy()
    regions = np.empty((len(ranks), order), dtype=np.int64)
    next_region = np.zeros(len(ranks), dtype=np.int64)
    for position in range(order):
        remaining = order - position - 1
        unresolved = np.ones(len(ranks), dtype=bool)
        while unresolved.any():
            rows = np.flatnonzero(unresolved)
            candidates = next_region[rows]
            counts = table[n_regions - candidates - 1, remaining]
            chosen = remainder[rows] < counts
            selected = rows[chosen]
            regions[selected, position] = candidates[chosen]
            next_region[selected] = candidates[chosen] + 1
            unresolved[selected] = False
            skipped = rows[~chosen]
            remainder[skipped] -= counts[~chosen]
            next_region[skipped] += 1
    if np.any(remainder != 0) or np.any(np.diff(regions, axis=1) <= 0):
        raise ValueError("Invalid combination ranks")
    return regions


@torch.no_grad()
def exemplar_auc_from_values(values, labels, weights):
    positive = values[:, labels].contiguous()
    negative, order = values[:, ~labels].sort(dim=1)
    negative_weights = weights[~labels][order]
    cumulative = torch.cat((values.new_zeros((len(values), 1)), negative_weights.cumsum(dim=1)), dim=1)
    lower = torch.searchsorted(negative, positive)
    upper = torch.searchsorted(negative, positive, right=True)
    credit = (cumulative.gather(1, lower) + cumulative.gather(1, upper)) / 2
    auc = (credit * weights[labels]).sum(dim=1) / (weights[labels].sum() * weights[~labels].sum())
    return auc.clamp(0, 1).masked_fill(~torch.isfinite(values).all(dim=1), float("nan"))


@torch.no_grad()
def exemplar_effects(scans, candidates, labels, weights, batch_size=64):
    """Return Omega AUC, Omega d, mean FC d, largest absolute edge d and its index."""
    order = candidates.shape[1]
    ii, jj = torch.triu_indices(order, order, offset=1, device=scans.device)
    variance = torch.diagonal(scans, dim1=1, dim2=2)
    output = []
    for start in range(0, len(candidates), batch_size):
        region = candidates[start:start + batch_size]
        omega = omega_only(scans, region, batch_size=batch_size)
        auc = exemplar_auc_from_values(omega, labels, weights)
        ri, rj = region[:, ii], region[:, jj]
        correlations = scans[:, ri, rj] / torch.sqrt(variance[:, ri] * variance[:, rj])
        edges = torch.atanh(correlations.clamp(-0.999999, 0.999999)).permute(1, 2, 0)
        mean_fc = edges.mean(dim=1, keepdim=True)
        values = torch.cat((omega[:, None, :], mean_fc, edges), dim=1)
        flat = values.reshape(-1, values.shape[-1])
        medians, mads = {}, {}
        for label in (True, False):
            class_values = flat[:, labels == label]
            class_weights = weights[labels == label]
            medians[label] = weighted_median(class_values, class_weights)
            mads[label] = weighted_median((class_values - medians[label][:, None]).abs(), class_weights)
        denominator = torch.sqrt((mads[True].square() + mads[False].square()) / 2)
        valid = torch.isfinite(flat).all(dim=1) & torch.isfinite(denominator) & (denominator > 0)
        effects = torch.full_like(denominator, float("nan"))
        effects[valid] = (medians[True][valid] - medians[False][valid]) / denominator[valid]
        effects = effects.reshape(len(region), -1)
        edge_abs = effects[:, 2:].abs()
        all_edges_valid = torch.isfinite(edge_abs).all(dim=1)
        largest_edge, edge_index = torch.nan_to_num(edge_abs, nan=-1).max(dim=1)
        largest_edge[~all_edges_valid] = float("nan")
        output.append((torch.stack((auc, effects[:, 0], effects[:, 1], largest_edge), dim=1).cpu().numpy(),
                       edge_index.cpu().numpy()))
    return (np.concatenate([x[0] for x in output]), np.concatenate([x[1] for x in output]))


def exemplar_scores(effects, polarity, objective):
    if objective == "omega_auc":
        return effects[:, 0] if polarity == 1 else 1.0 - effects[:, 0]
    directional = polarity * effects[:, 1]
    if objective == "omega_d":
        return directional
    return directional - np.maximum(np.abs(effects[:, 2]), effects[:, 3])
