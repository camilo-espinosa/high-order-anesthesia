from pathlib import Path

import numpy as np
import pandas as pd


def regional_enrichment(selection_dir, output_dir, dataset, order, direction):
    """Load or calculate the top-one-percent regional participation for one case."""
    target = Path(output_dir) / dataset / f"order_{order}"
    table_path = target / f"{direction}_enrichment.csv"
    ids_path = target / f"{direction}_candidate_ids.npy"
    if table_path.is_file() and ids_path.is_file():
        return pd.read_csv(table_path)
    candidates = np.load(Path(selection_dir) / "candidates" / f"nplets_n{order}.npy", mmap_mode="r")
    with np.load(Path(selection_dir) / dataset / f"n{order}" / "per_set.npz") as source:
        auc = source["auc_omega"]
    if len(auc) != len(candidates):
        raise ValueError(f"Candidate and score lengths differ: {dataset}, {order}")
    score = auc if direction == "R_higher" else -auc
    k = max(1, int(len(score) * .01))
    ids = np.argpartition(-score, k)[:k]
    counts = np.bincount(np.asarray(candidates[ids]).ravel(), minlength=82)
    enrichment = counts / (k * order / 82)
    if not np.isclose(enrichment.mean(), 1):
        raise ValueError("Regional participation is inconsistent with the number of selected sets")
    frame = pd.DataFrame({"dataset": dataset, "order": order, "direction": direction,
                          "roi_index": np.arange(82), "roi_id": np.arange(1, 83),
                          "count": counts, "n_selected": k, "enrichment": enrichment})
    target.mkdir(parents=True, exist_ok=True)
    np.save(ids_path, ids)
    frame.to_csv(table_path, index=False)
    return frame
