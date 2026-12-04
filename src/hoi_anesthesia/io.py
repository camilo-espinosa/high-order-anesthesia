from collections import defaultdict
import h5py


def load_covariance_dict(filepath, lazy=False):
    """
    Parameters
    ----------
    filepath : str
        Path to the .h5 file.
    lazy : bool
        If False (default)  → load every dataset into RAM (returns plain NumPy arrays).
        If True             → return h5py.Dataset handles (zero-copy); file must stay open.

    Returns
    -------
    covs : dict
        Two-level dict: covs[dataset][state] = ndarray | h5py.Dataset
    """
    covs = defaultdict(dict)

    if lazy:
        # keep file handle alive by attaching it to the dictionary itself
        h5f = h5py.File(filepath, "r")
        covs["_h5file"] = h5f  # so GC won't close it
        for dataset in h5f:
            for state in h5f[dataset]:
                covs[dataset][state] = h5f[dataset][state]  # h5py.Dataset
    else:
        with h5py.File(filepath, "r") as h5f:
            for dataset in h5f:
                for state in h5f[dataset]:
                    covs[dataset][state] = h5f[dataset][state][:]
    return covs




