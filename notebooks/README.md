# Analysis notebooks

Run notebooks from within the repository using the environment described in the [root README](../README.md). See the accompanying article for the methods. Numerical results and checkpoints are saved under `results/`; figures are saved under `figures/`, in subfolders matching the notebooks.

## Preprocessing

| Notebook | Inputs and outputs |
|---|---|
| [R0_A_preprocessing](00_data_preparation/R0_A_preprocessing.ipynb) | Reads the input data and generates covariance matrices. Run first. |
| [R0_B_inputs_and_design](00_data_preparation/R0_B_inputs_and_design.ipynb) | Reads the covariance matrices and input metadata; produces study input summaries. |

## Main analyses

Run these in the order shown. R1_B calculates or reuses the selected-order checkpoints needed for Figure 2; R2_A reuses those checkpoints.

| Notebook | Analysis and prerequisites |
|---|---|
| [R1_A_exemplars](01_omega_signatures/R1_A_exemplars.ipynb) | Selects exemplars; requires R0_A. |
| [R1_B_regional_enrichment](01_omega_signatures/R1_B_regional_enrichment.ipynb) | Calculates selected-order enrichment and generates Figure 2; requires R1_A. |
| [R2_A_selection_free](02_widespread_signatures/R2_A_selection_free.ipynb) | Calculates selection-free results and shared candidate sets; requires R0_A. |
| [R3_A_coupling_magnitude](03_pairwise_connectivity/R3_A_coupling_magnitude.ipynb) | Compares higher-order and pairwise measures; requires R2_A. |
| [R4_A_uniform_search](04_heldout_and_stimulation/R4_A_uniform_search.ipynb) | Calculates held-out and within-animal results; requires R2_A candidate sets. |
| [R4_B_stimulation](04_heldout_and_stimulation/R4_B_stimulation.ipynb) | Calculates stimulation comparisons; requires R2_A and R4_A. |
| [R5_A_transfer](05_cross_dataset_transfer/R5_A_transfer.ipynb) | Calculates cross-dataset transfer; requires R2_A. |

## Supplementary analyses

| Notebook | Analysis and prerequisites |
|---|---|
| [S1_A_toy_systems](supplementary/S1_toy_systems/S1_A_toy_systems.ipynb) | Gaussian toy systems. |
| [S2_A_block_permutations](supplementary/S2_block_permutations/S2_A_block_permutations.ipynb) | Block permutations; requires R0_A and R2_A candidate sets. |
| [S3_A_within_animal](supplementary/S3_within_animal/S3_A_within_animal.ipynb) | Within-animal comparisons; requires R4_A. |
| [S4_A_per_condition](supplementary/S4_per_condition/S4_A_per_condition.ipynb) | Condition-specific and within-animal comparisons; requires R2_A and R4_A. |
| [S5_A_exemplars](supplementary/S5_effect_exemplars/S5_A_exemplars.ipynb) | Effect-selected exemplars; requires R1_A. |
| [S6_A_exemplars](supplementary/S6_dissociation_exemplars/S6_A_exemplars.ipynb) | Dissociation-selected exemplars; requires R1_A. |
| [S7_A_regional_enrichment](supplementary/S7_regional_enrichment/S7_A_regional_enrichment.ipynb) | Enrichment across orders; requires R2_A and reuses the shared results from R1_B. |
| [S8_A_cross_dataset_exemplars](supplementary/S8_cross_dataset_exemplars/S8_A_cross_dataset_exemplars.ipynb) | Cross-dataset exemplar comparisons; requires R1_A. |
| [S9_A_annealing_search](supplementary/S9_annealing_validation/S9_A_annealing_search.ipynb) | Annealing-based held-out search; requires R0_A. |
| [S9_B_annealing_summary](supplementary/S9_annealing_validation/S9_B_annealing_summary.ipynb) | Summarises the S9 search; requires S9_A. |
