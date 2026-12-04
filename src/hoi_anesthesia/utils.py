import torch
from typing import List, Tuple
import heapq


def pairwise_fisher_z(covariances: torch.Tensor, nplets: torch.Tensor) -> torch.Tensor:
    """Return (n-plets, scans, edges), in upper-triangle region order."""
    if covariances.ndim != 3 or covariances.shape[-1] != covariances.shape[-2]:
        raise ValueError("Covariances must have shape (scans, regions, regions).")
    if nplets.ndim != 2 or nplets.shape[1] < 2:
        raise ValueError("N-plets must have shape (candidates, order >= 2).")
    sub = covariances[:, nplets[:, :, None], nplets[:, None, :]].permute(1, 0, 2, 3)
    variance = sub.diagonal(dim1=-2, dim2=-1)
    if not torch.isfinite(sub).all() or torch.any(variance <= 0):
        raise ValueError("FC requires finite covariances with positive variances.")
    std = variance.sqrt()
    correlations = sub / (std.unsqueeze(-1) * std.unsqueeze(-2))
    edges = torch.triu_indices(nplets.shape[1], nplets.shape[1], 1, device=sub.device)
    return correlations[..., edges[0], edges[1]].clamp(-0.999999, 0.999999).atanh()














def delta_O(X, n_c):
    O_C = X[:n_c, :]  # (n_c, B)
    O_NR = X[n_c:, :]  # (N_subjects-n_c, B)
    mean_C = O_C.mean(axis=0)  # (B,)
    mean_NR = O_NR.mean(axis=0)  # (B,)
    delta_O = mean_C - mean_NR  # (B,)
    delta_O_NR = mean_NR - mean_C  # (B,)
    return delta_O, delta_O_NR




class TailKeeperPR:
    """
    Keeps top Np n-plets for:
      - PR AUC with C as positive (pr_c_pos)
      - PR AUC with NR as positive (pr_nr_pos)

    We use two independent min-heaps:
      - heap_c: top Np by pr_c_pos
      - heap_nr: top Np by pr_nr_pos

    Returned lists are sorted descending by score.
    """

    def __init__(self, Np: int):
        self.Np = Np
        self.heap_c: List[Tuple[float, Tuple[int, ...]]] = []
        self.heap_nr: List[Tuple[float, Tuple[int, ...]]] = []

    def add(self, pr_c_pos: float, pr_nr_pos: float, nplet: Tuple[int, ...]):
        # --- Top Np for C-positive PR AUC ---
        if len(self.heap_c) < self.Np:
            heapq.heappush(self.heap_c, (pr_c_pos, nplet))
        elif pr_c_pos > self.heap_c[0][0]:
            heapq.heapreplace(self.heap_c, (pr_c_pos, nplet))

        # --- Top Np for NR-positive PR AUC ---
        if len(self.heap_nr) < self.Np:
            heapq.heappush(self.heap_nr, (pr_nr_pos, nplet))
        elif pr_nr_pos > self.heap_nr[0][0]:
            heapq.heapreplace(self.heap_nr, (pr_nr_pos, nplet))

    def get_results(self):
        """
        Returns:
            top_c:  list[(pr_c_pos, nplet)] sorted by pr_c_pos descending
            top_nr: list[(pr_nr_pos, nplet)] sorted by pr_nr_pos descending
        """
        top_c = sorted(self.heap_c, key=lambda x: -x[0])
        top_nr = sorted(self.heap_nr, key=lambda x: -x[0])
        return top_c, top_nr








