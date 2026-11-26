# High-order brain interactions distinguish awake states, general anesthesia, and recovery under deep brain stimulation

Code accompanying the paper:

> **High-order brain interactions distinguish awake states, general anesthesia, and recovery under deep brain stimulation**  
> [manuscript](https://doi.org/10.64898/2026.06.01.728390)

---

## Overview

We apply multivariate information theory — specifically O-information (Ω) — to resting-state fMRI data from non-human primates to characterise how higher-order brain interactions reorganise across states of responsiveness. Ω > 0 indicates redundancy-dominated dynamics; Ω < 0 indicates synergy-dominated dynamics.

Two complementary datasets are analysed:

| Dataset | Conditions |
|---------|-----------|
| **MA** (multi-anesthesia) | Wakefulness + propofol, sevoflurane, ketamine |
| **DBS** (deep brain stimulation) | Wakefulness + propofol anesthesia + central-thalamus stimulation at two intensities |

The primary revision analysis is a **dissociation analysis** (see
[`DISSOCIATION_PROCEDURE.md`](DISSOCIATION_PROCEDURE.md)): for *n* ∈ {3, …, 9} it asks which sets of
regions (*n*-plets) show a change in Ω between **responsive (R, awake)** and **non-responsive (NR)**
scans that mean within-n-plet FC and every single edge of the same set do not reproduce
(D = d̃_Ω − max(|d̃_mean FC|, max_e |d̃_e|)). Two polarities are searched separately:

- **Redundant (+)** — Ω larger in R than in NR
- **Synergistic (−)** — Ω smaller in R than in NR

Orders 3-4 use exhaustive ranking and orders 5-9 a simulated-annealing archive (top 1,000 per order
and polarity). Inference is an exact block permutation (animal × condition) of the whole ranking
pipeline; selected networks, maps and examples are descriptive and in-sample. There is **no held-out
validation**: leave-one-animal-out and leave-one-pair-out analyses were dropped because the datasets
have too few animals (and DBS responsiveness is confounded with animal identity). The archived
LOAO/LOPO notebooks are in `notebooks/supplementary/discarded/`.

For MA, classification compares awake scans against deep propofol, ketamine, and
deep sevoflurane (24 reference and 56 NR scans). Moderate propofol and moderate
sevoflurane are retained in condition-wise plots but excluded from optimisation,
scores, regional-map calculations, and primary statistical comparisons. DBS
classification is unchanged; low CT remains descriptive only.

---

## Repository structure

```
high-order-anesthesia/
├── data/
│   ├── covariance_matrices_gc.h5   # Pre-computed matrices
│   └── README.md                   # HDF5 format documentation
├── results/
│   └── README.md                   # Intermediate file inventory
├── src/hoi_anesthesia/             # Shared Python utilities
│   ├── io.py                       # load_covariance_dict, save_results
│   ├── utils.py                    # max_difference_pairs, evaluate_nplet_batched, …
│   ├── thoi_utils.py               # simulated_annealing_parallel wrapper
│   ├── validation.py               # Legacy LOAO utilities (not used by the current analysis)
│   ├── preprocessing.py
│   ├── stats.py
│   └── plotting.py                 # plot_cocomac_region_values (Plotly brain maps)
└── notebooks/
    ├── 00_preprocessing.ipynb           # Covariance matrix computation (example)
    ├── R1_discrimination/
    │   ├── R1_A_O_fc_dissociation.py    # Dissociation ranking, D, exact block permutations
    │   ├── R1_B_dissociation_diagnostics.ipynb  # Scale/availability, winners, family support
    │   ├── R1_C_fig2.ipynb              # Violin plots + brain maps
    │   ├── R1_D_reviewer_followups.ipynb # Unselected prevalence, transfer, stimulation, offsets
    │   └── R1_E_article_figures.ipynb   # Compact article figures with explanations
    ├── R2_order_effects/
    │   └── R2_A_fig3.ipynb              # Legacy PR-AUC vs order (to be retired)
    ├── R3_cross_dataset/
    │   └── R3_A_fig4.ipynb              # Cross-dataset evaluation + Table 1                  → Fig 4
    └── supplementary/
        ├── S1_brainmaps_all_orders.ipynb   # Brain maps at all orders 3–9                     → Fig S5
        ├── S2_merged_maps.ipynb            # Merged MA+DBS participation maps                 → Fig S6
        ├── S3_order_robustness.ipynb       # Top-50 n-plets robustness check                  → Fig S3
        └── S4_combined_dataset.ipynb       # Optimal n-plets on combined MA+DBS               → Fig S4b
```

---

## Setup

Clone the repository:

```bash
git clone https://github.com/camilo-espinosa/high-order-anesthesia.git
cd high-order-anesthesia
```

Create and activate a virtual environment (recommended):

```bash
python -m venv .high_order_anesthesia_repo
# Windows
.high_order_anesthesia_repo\Scripts\activate
# macOS / Linux
source .high_order_anesthesia_repo/bin/activate
```

Install Python dependencies:

```bash
pip install -r requirements.txt
```

Install PyTorch with CUDA support (recommended for GPU acceleration):

```bash
# CUDA 12.4 example — adjust to your CUDA version
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

See [https://pytorch.org/get-started/locally/](https://pytorch.org/get-started/locally/) for other CUDA versions.

---

## Data

The covariance matrix file `data/covariance_matrices_gc.h5` is **included in this repository** (12 MB).

These matrices were computed from raw fMRI time series published with the original datasets:

- **MA dataset**: Uhrig et al. (2018) — [https://zenodo.org/records/10572216](https://zenodo.org/records/10572216) (`CoCoMac/timeseries.npy`)
- **DBS dataset**: Tasserie et al. (2022) — contact corresponding authors

The notebook `notebooks/00_preprocessing.ipynb` documents the full preprocessing pipeline for reproducibility. See `data/README.md` for the HDF5 schema.

---

## Running the notebooks

Run notebooks in order from the project root (`high-order-anesthesia/`). Each notebook sets `os.chdir` automatically if run from a subdirectory.

| Step | Notebook | Output |
|------|----------|--------|
| 0 | `00_preprocessing.ipynb` | `data/covariance_matrices_gc.h5` |
| 1 | `R1_A_O_fc_dissociation.py` | `results/R_1_A_omega_fc_dissociation/` rankings, dissociation tables, exact-null inference |
| 2 | `R1_B_dissociation_diagnostics.ipynb` | `R1_B_*.csv/png` in the same folder |
| 3 | `R1_C_fig2.ipynb` | Violins and brain maps |
| 4 | `R1_D_reviewer_followups.ipynb` | Unselected prevalence, fixed-network transfer, CT projections, awake offsets |
| 5 | `R1_E_article_figures.ipynb` | `results/R1_E_article_figures/` article figures and captions |
| S | `R2_A_fig3.ipynb`, `R3_A_fig4.ipynb`, `supplementary/` | Legacy PR-AUC analyses; not part of the current article analysis |

Steps 0–1 are computationally intensive (GPU recommended). Steps 2–5 load saved results; see
[`notebooks/README.md`](notebooks/README.md). Scripts and notebook cells are run by the user.

---

## Citation

If you use this code, please cite the associated paper (citation details will be updated upon publication) and the THOI library:

```bibtex
@article{belloli2025thoi,
  title={THOI: An efficient and accessible library for computing higher-order interactions enhanced by batch-processing},
  author={Belloli, Laouen and Mediano, Pedro and Cofre, Rodrigo and Slezak, Diego Fernandez and Herzog, Ruben},
  journal={PLoS One},
  volume={21},
  number={5},
  pages={e0348005},
  year={2026}
}
```
