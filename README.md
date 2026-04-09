# Radar Rainfall Nowcasting for Lombardy

This project is a ConvLSTM-based nowcasting pipeline for short-term rainfall prediction over a target geographic area.

The model receives a sequence of recent radar precipitation maps and forecasts the next maps in the sequence. In the default configuration, the model uses 6 input frames and predicts 6 future frames. The pipeline includes training, testing, baseline comparison, and export of visual and numeric results.

## Project Overview

The pipeline performs four core tasks:

1. Data preparation and loading.
	The code loads a local Zarr radar dataset or, if missing, prepares it from ARCO remote data.
2. Sequence construction and model training.
	Radar fields are converted into temporal input/output windows and used to train a ConvLSTM nowcaster.
3. Evaluation and baseline comparison.
	The trained model is evaluated on a test partition and compared against a persistence baseline.
4. Result export.
	The pipeline saves the best checkpoint, loss curve, metrics JSON, and an example forecast sequence as PNG/GIF.

## File Guide

- `run_nowcasting.py`
Main entrypoint that orchestrates the complete workflow.
Use this file when you want to run the full pipeline end to end.
It coordinates configuration, data loading, model training, evaluation, and artifact export.
It is intentionally lightweight: orchestration only, no low-level implementation details.

- `nowcasting_core.py`
Configuration (`Config`), local/remote data loading, sequence dataset, dataloaders, and training loop.
This is the main file to edit when changing experimental setup.
Typical edits here include:
- dataset path (`local_zarr_path`)
- spatial and temporal ranges
- sequence lengths (`n_in`, `n_out`)
- training hyperparameters (epochs, learning rate, batch size)
- output directories
It also includes:
- conversion helpers between rainfall and log space
- remote dataset preparation from ARCO credentials
- PyTorch dataset class (`RadarSeqLazy`)
- train/validation/test temporal partition logic

- `nowcasting_model.py`
Model architecture: `ConvLSTMCell` and `ConvLSTMNowcaster`.
Edit this file when you want to modify model capacity or architecture behavior.
Typical changes include hidden channels, kernel size, or decoder behavior.
Keeping model logic isolated here makes architecture experiments easier without touching data and evaluation code.

- `nowcasting_eval.py`
Model metrics, persistence baseline metrics, and output generation (plots, JSON, GIF).
This is the reference file for how performance is measured.
It contains:
- loss and error metrics in log space and mm/h
- rain-only metrics above threshold
- persistence baseline implementation for comparison
- output writers for `metrics.json`, loss curve, and forecast visualizations
Edit this file when you need to add new evaluation metrics or change result reporting.

- `nowcasting_technical_report.pdf`
Technical report that summarizes model choice, preprocessing decisions, experimental setup, and result interpretation.
Use this file for a complete narrative view of the project.

## Data And Sources

Radar precipitation data is managed as Zarr datasets. The pipeline is designed to run from local data for speed and reproducibility.

### Data source

The remote source is ARCO radar data (configured through authenticated URL construction).

### What is used inside the dataset

The pipeline uses radar rainfall intensity fields (`RR`) and computes a log-transformed version (`RR_log`) for stable model training.

Main preprocessing steps are:

1. Spatial crop to the configured geographic bounding box (`lat_min`, `lat_max`, `lon_min`, `lon_max`).
2. Temporal subset using configured start/end dates.
3. Spatial coarsening (default factor: 2).
4. Rainfall clipping and log transform for model input.

### Temporal setup used by the model

- Input length (`n_in`): 6 frames
- Forecast length (`n_out`): 6 frames
- Train period: 2024-04-01 to 2024-06-01
- Validation period: 2024-06-01 to 2024-06-15
- Test period: 2024-06-15 to 2024-06-30

Main data functions are in `nowcasting_core.py`:

- `build_remote_dataset_url(...)`
- `prepare_local_dataset_from_remote(...)`
- `load_local_dataset(...)`

Default dataset path in `Config` is:

```python
Path("data/radar_dataset.zarr")
```

To run `run_nowcasting.py`, choose one of these options:

1. place your dataset at `data/radar_dataset.zarr`
2. update `Config.local_zarr_path` in `nowcasting_core.py` to your actual local dataset path

If no local dataset is found and credentials are not available, dataset loading will fail.

## ARCO Credentials (Optional)

If local data is missing and you want automatic remote preparation, set:

- `ARCO_USERNAME`
- `ARCO_ACCESS_KEY`

PowerShell example:

```powershell
$env:ARCO_USERNAME="your-username"
$env:ARCO_ACCESS_KEY="your-access-key"
```

When these variables are set, the pipeline can prepare the local dataset automatically from the remote source.

## Installation

Use Python 3.10+.

```bash
pip install -r requirements.txt
```

## Run

```bash
python run_nowcasting.py
```

## Outputs

Default output directory:

```text
outputs/radar_nowcasting
```

Generated artifacts:

- `checkpoints/best.pt`
- `metrics.json`
- `loss_curve.png`
- `example_forecast/input_last.png`
- `example_forecast/forecast_t01.png` ... `forecast_t06.png`
- `example_forecast/forecast.gif`

## Metrics

The evaluation reports:

- MSE and MAE in log-transformed rainfall space
- MAE in mm/h
- rain-only metrics above threshold
- the same metrics for persistence baseline

The persistence baseline repeats the last observed frame across the forecast horizon.

This comparison is useful to verify that the ConvLSTM learns non-trivial temporal dynamics and is not only reproducing the most recent observation.

## Notes

- Large datasets and generated outputs are intentionally ignored by `.gitignore`.
- To adapt the pipeline to other dates/areas, edit `Config` in `nowcasting_core.py`.
- Technical report: see [nowcasting_technical_report.pdf](nowcasting_technical_report.pdf).
