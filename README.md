# High-order brain interactions distinguish wakefulness, anaesthesia, and modulation by deep brain stimulation

Analysis code accompanying the article *High-order brain interactions distinguish wakefulness, anaesthesia, and modulation by deep brain stimulation*. See the article for the study design and methods.

## Setup

Create a Python environment and install the dependencies from the repository root:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install jupyterlab
```

Install a CPU or CUDA build of PyTorch following the [PyTorch installation guide](https://pytorch.org/get-started/locally/). The larger searches benefit from a CUDA GPU. Start Jupyter with `jupyter lab` and follow the [notebook guide](notebooks/README.md).

## Repository

- [data/](data/) contains the input time series, scan metadata, and surface assets. See the [data guide](data/README.md).
- [notebooks/](notebooks/) contains preprocessing, main analyses, and supplementary analyses.
- [src/hoi_anesthesia/](src/hoi_anesthesia/) contains functions used by the notebooks.
- `results/` contains generated numerical results and checkpoints.
- `figures/` contains generated figures, organized by notebook folder.

Run preprocessing first. The [notebook guide](notebooks/README.md) lists the remaining notebooks and their dependencies. Existing checkpoints are reused where supported by the notebooks.

## Citation

Please cite the accompanying article and the THOI library when using this code:

Belloli L, Mediano P, Cofré R, Slezak DF, Herzog R. THOI: An efficient and accessible library for computing higher-order interactions enhanced by batch-processing. *PLOS ONE*. 2026;21(5):e0348005.
