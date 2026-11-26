# Notebooks

All notebooks should be run from the repository root (`high-order-anesthesia/`).
Each notebook sets `sys.path` and `os.chdir` automatically.

Run notebooks in the order below. Computationally intensive steps benefit from a CUDA GPU via the THOI library.

---

## Diagnostics - preprocessing sensitivity

| Notebook | Tests |
|----------|-------|
| [`diagnostics/01_A_preprocessing_assumptions.ipynb`](diagnostics/01_A_preprocessing_assumptions.ipynb) | Regional global signal, spectra/notch, effective sample size and segment covariance reliability. |
| [`diagnostics/01_B_omega_sensitivity.ipynb`](diagnostics/01_B_omega_sensitivity.ipynb) | Exhaustive orders 3 and 4 only for V0/V1/V2/V3/V4/V3r; per-dataset and pooled separation scores; four figure cells per version. |
| [`diagnostics/02_search_benchmark.py`](diagnostics/02_search_benchmark.py) | Legacy LOAO helper (exhaustive-versus-annealing at order 5 on LOAO training folds). Not part of the current analysis. |

Each test has a short description, plots and an interpretation from the previous diagnostic run.
The new exhaustive results are not anticipated in the interpretation cells.
Phase 2 defines its variants directly; it does not depend on Phase 1 flags.
Outputs in `results/diagnostics/` include figures, covariance variants, CSV summaries and
`01_B_nplet_omega_summaries.h5` (every scan-level Omega in float64, class medians, mean C-minus-NR
delta and `pr_auc_C` / `pr_auc_NR`). Within each `variant/dataset/order` group,
`omega[scan, nplet]` aligns with zero-based region indices in `nplets[nplet, region]`
and dataset/state/class/local scan indices in `scans/dataset`. Region indices are shared hard links
to `nplets/order`.
All states, including descriptive states, are saved; only C/NR scans enter class summaries.
The `combined` groups contain scores calculated directly from pooled MA/DBS scans during each batch,
not averages of dataset scores; combined scan-level values remain stored in MA and DBS without duplication.
Both APs use higher Omega as the score, with C or NR as positive; ties match scikit-learn average precision.
The maximum of each AP selects one n-plet per positive class, not the maximum/minimum of a single AP.
Exhaustive enumeration writes batches directly to compressed HDF5 (about 24 GB before compression
for all six variants). Rerunning the calculation cell recreates this file.
Each order clears unused GPU cache in `finally` and reports PyTorch live/reserved memory;
MA/DBS share a 512-n-plet batch so pooled scores do not require a second pass over saved Omega.
Cache cleanup cannot free live tensors retained by interrupted tracebacks; restart that kernel
if live memory stays high. These edits take effect on the next execution, not in an already running cell.
Each version has four separate figure cells: all-state Omega violins and C/NR violins for
the C-positive and NR-positive AP maxima selected on MA, DBS and pooled scans.
Each figure includes orders 3/4 as panels. All-state violins use every scan/n-plet value in a
chunked 1,024-bin Gaussian density estimate, with no subsampling; selected-n-plet plots use every
relevant C/NR scan. The selections and figures are saved when their plot cells run.
The plotting setup and individual plot cells can run from the project directory without recalculation.
The final summary compares maximum saved PR-AUC across preprocessing versions separately for
MA, DBS and pooled scans, each order and each positive class, retaining exact ties.
It saves all version maxima and the winning versions to `01_B_preprocessing_pr_auc_comparison.csv`
and `01_B_best_preprocessing_pr_auc.csv`. These are selected in-sample scores.
Legacy reports, verdict JSONs, random-sampling exports and superseded figures are not refreshed.

---

## 00 — Preprocessing (optional)

| Notebook | Description |
|----------|-------------|
| [`00_preprocessing.ipynb`](00_preprocessing.ipynb) | Regenerates the primary covariance file using regional GSR on DBS only, leaving MA unchanged, and duration matching. Required before the dissociation analysis; the bundled file is not automatically updated. |

---

## R1 — Dissociation of responsive vs non-responsive states

The analysis asks which sets of regions show an R-versus-NR change in Omega that mean FC and every
single edge do not reproduce (D). There is no held-out validation: LOAO/LOPO were dropped because
of too few animals, and their notebooks are archived in `supplementary/discarded/`. All AUCs are
in-sample and descriptive. The workflow is specified in
[`DISSOCIATION_PROCEDURE.md`](../DISSOCIATION_PROCEDURE.md). Its notebooks use short,
sequential stage cells with explanations and partial outputs rather than hidden pipeline
wrappers. The user executes the notebooks.

| Notebook |    Description    | Output |
|----------|-------------|--------|
| [`R1_discrimination/R1_A_O_fc_dissociation.py`](R1_discrimination/R1_A_O_fc_dissociation.py) | Stages 0–7: animal-aware inputs, label-free measures, exhaustive context for orders 3–4 and saved 100,000-sample context for 5–9, exhaustive ranking for 3–4 and annealing top-K archives for 5–9, dissociation against mean FC and every edge, exact selection-aware block permutations, descriptive models/maps and MA/DBS replication. K = 1,000 only; no LOAO/LOPO or performance contest. | `results/R_1_A_omega_fc_dissociation/`: scan tables, measure HDF5s, shared sample indices, global-context CSVs/figures, ranking and dissociation checkpoints, exact-null tables, characterization and overlap outputs. |
| [`R1_discrimination/R1_B_dissociation_diagnostics.ipynb`](R1_discrimination/R1_B_dissociation_diagnostics.ipynb) | Reads observed R1_A checkpoints only. Separately per dataset/order/polarity: raw-gap/MAD diagnostics, effect and D distributions/upper tails, AUC versus D, eligible AUC distributions, maximum-AUC-with-D-positive and maximum-D winners, top-AUC subsets and family support. Exploratory/in-sample; no new p-values or brain rendering. | Existing dissociation results folder: `R1_B_*.csv` numerical summaries/candidates and `R1_B_*.png` diagnostics. Run before R1_C Part 3. |
| [`R1_discrimination/R1_D_reviewer_followups.ipynb`](R1_discrimination/R1_D_reviewer_followups.ipynb) | Four order-separated follow-ups: unselected directional AUC prevalence versus all exact block assignments (observed included; maximum-over-orders correction); fixed R1_B winner transfer to the independent dataset; CT stimulation projections with animal summaries; fixed-network awake offsets across saved preprocessing variants (orders 3-4). No searches or brain rendering. Only background prevalence receives new permutation p-values; remaining outputs are descriptive. | Existing dissociation results folder: `R1_D_*.csv`, observed background AUC HDF5s and PNGs. Requires R1_A measure checkpoints, R1_B winner table and saved 01_B sensitivity HDF5; does not require R1_C to finish. |
| [`R1_discrimination/R1_E_article_figures.ipynb`](R1_discrimination/R1_E_article_figures.ipynb) | Compact publication set: three main figures (design/background; mean D and availability; four anatomy/violin/effect examples) and two supplements (transfer/stimulation; selection diagnostics). Reuses A/B/C/D tables and only four existing brain membership PNGs: order-4 synergy/order-8 redundancy in MA/DBS. Shows and saves each image, followed by brief data-driven Results and Discussion. No preprocessing comparison or new measures/searches. | `results/R1_E_article_figures/`: five `R1_E_{Fig1,Fig2,Fig3,S1,S2}_*.{png,pdf}` pairs (PNG 600 dpi), `R1_E_figure_captions.csv`, selected-example and scale-summary CSVs. Inputs remain in the fixed dissociation folder. Requires R1_D sections 1-3 only, not its offset section. |
| [`supplementary/discarded/`](supplementary/discarded) | **Archived, not used in the article:** `R1_A_loao`, `R1_A2_loao_anova`, `R1_A3_loao_logistic`, `R1_D_synergy_loao` (leave-one-animal-out selection and pairwise baselines), `R1_X_exhaustive_maximum`, `S4_lopo_(old implementation)`, `R1_B_region_sampling`, `R1_C_fig2_(old)` and the earlier `R_1_A_omega_fc_dissociation` notebook. LOAO was dropped because the number of animals does not support held-out evaluation. | Legacy outputs under `results/` are not refreshed. |
| [`R1_discrimination/R1_C_fig2.ipynb`](R1_discrimination/R1_C_fig2.ipynb) | **Figure 2** – Part 1: manual/automatic descriptive scan-level violins, animal-condition means and counts, weighted AUC/effect/D annotations and effect-component panels; no scan-level significance tests. Stage-5 order-level mean-D inference is displayed separately, not attributed to exemplars. Part 2: original null-normalized CoCoMac maps. Part 3: order-separated exceptional-network membership, top-AUC participation and best incident-network AUC maps from R1_B. All brain rendering stays here. | `results/fig2_violins_{dataset}.pdf`; fixed dissociation folder: violin PNGs/metric/count CSVs, `fig2_order_level_inference.{png,pdf}`, original maps, `R1_C_*_exceptional_*.png`, per-order layouts and region/export tables. |

---

### Dropped: LOAO workflow

The leave-one-animal-out selection and pairwise-baseline workflow (`R1_A_loao`, `R1_D_synergy_loao`,
`validation.py`, `diagnostics/02_search_benchmark.py`) is no longer part of the analysis: with three
awake MA animals, two NR DBS animals and DBS responsiveness confounded with animal identity, held-out
folds are one-class and cannot support a meaningful estimate. The code and archived notebooks remain
for reference only; none of their results are used in the article.

---

## R2 — Order effects

| Notebook | Description | Output |
|----------|-------------|--------|
| [`R2_order_effects/R2_A_fig3.ipynb`](R2_order_effects/R2_A_fig3.ipynb) | **Figure 3** – Ω boxplots per interaction order (C vs NR macrostates) and PR-AUC vs order line plots comparing HOI against mean functional connectivity (FC_mean_z). | Fig 3 |

---

## R3 — Cross-dataset generalisation

| Notebook | Description | Output |
|----------|-------------|--------|
| [`R3_cross_dataset/R3_A_fig4.ipynb`](R3_cross_dataset/R3_A_fig4.ipynb) | **Figure 4** – Evaluates each dataset's optimal n-plets on the *opposite* dataset (cross) and same dataset (within). Violin plots + **Table 1** (PR-AUC summary, LaTeX output). | Fig 4, Table 1 |

---

## Supplementary

| Notebook | Description | Figure |
|----------|-------------|--------|
| [`supplementary/S1_brainmaps_all_orders.ipynb`](supplementary/S1_brainmaps_all_orders.ipynb) | CoCoMac brain maps for every interaction order 3–9 (both polarities, both datasets). | Fig S5 |
| [`supplementary/S2_merged_maps.ipynb`](supplementary/S2_merged_maps.ipynb) | Merged MA+DBS regional participation maps. | Fig S6 |
| [`supplementary/S3_order_robustness.ipynb`](supplementary/S3_order_robustness.ipynb) | Repeats `R2_A_fig3` using the **top-50** n-plets instead of the single best, to verify robustness of order effects. | Fig S3 |
| [`supplementary/S4_combined_dataset.ipynb`](supplementary/S4_combined_dataset.ipynb) | Violin plots for all four optimal n-plets evaluated on the combined MA+DBS scan pool. | Fig S4b |

---
