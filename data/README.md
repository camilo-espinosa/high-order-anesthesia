# Data

The analyses use two macaque datasets:

- `data_MA.mat` contains wakefulness and multi-anaesthesia runs.
- `scan_metadata.csv` identifies each scan by dataset, state, zero-based scan index, animal, session and run.
- [visualization/](visualization/) contains the cortical surface and region mapping used for brain maps.

The MA dataset was described by Uhrig et al. (2018). Related time series are available from [Zenodo](https://zenodo.org/records/10572216) in `CoCoMac/timeseries.npy`. For DBS data, contact the corresponding authors of Tasserie et al. (2022).

The cleaned DBS time-series file `data_DBS.mat` is not publicly available. The processed covariance matrices for both datasets are included in `results/00_data_preparation/R0_A_preprocessing/`, including the MA last-250-volume matrices. Analysis notebooks can use these matrices without the DBS time series; regenerating the matrices with R0_A requires the original inputs.

## Covariance matrices

[R0_A_preprocessing.ipynb](../notebooks/00_data_preparation/R0_A_preprocessing.ipynb) reads the cleaned MATLAB inputs and writes Gaussian-copula covariance matrices to `results/00_data_preparation/R0_A_preprocessing/`. For DBS, it regresses the regional global signal from each full scan and then retains every other sample. For MA, it retains the first 250 samples. Both resulting time series have 250 samples per scan. The notebook also writes a separate MA matrix file based on the last 250 samples.

Each HDF5 file has groups for the datasets and their states. A state dataset has shape `(number of scans, 82, 82)`. Its scan order follows `scan_index` in `scan_metadata.csv`.

| Dataset | State keys |
|---|---|
| MA | `MA_awake`, `moderate_propofol`, `deep_propofol`, `ketamine`, `ts_selv2`, `ts_selv4` |
| DBS | `DBS_awake`, `ts_off`, `ts_on_3V_control`, `ts_on_5V_control`, `ts_on_3V`, `ts_on_5V` |

The 82 variables correspond to CoCoMac Regional Map regions. The DBS `control` keys denote ventral lateral thalamic stimulation. The other stimulation keys denote central-thalamic stimulation at 3 V or 5 V.
