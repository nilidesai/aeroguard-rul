# AeroGuard RUL

<div align="justify>
**Remaining Useful Life Prediction for Turbofan Engines**

AeroGuard RUL is an experimental machine learning project using NASA's C-MAPSS turbofan engine degradation dataset to study Remaining Useful Life (RUL) prediction.

The project is currently focused on understanding the dataset, building a validated data-loading pipeline, and exploring sensor measurements. Future work will investigate prediction intervals and their potential use in maintenance planning.

## Objectives

- Load and validate the C-MAPSS dataset.
- Explore sensor measurements across engine operating cycles.
- Construct RUL targets for model training.
- Experiment with time-series features and machine learning models.
- Investigate prediction intervals using quantile regression and Conformal Prediction.
- Evaluate prediction accuracy and uncertainty.
- Explore maintenance decision policies.

## Dataset

**NASA C-MAPSS Turbofan Engine Degradation Simulation Data Set**

The dataset contains engine operating cycles, three operational settings, and 21 sensor measurements.

| Subset | Training engines | Test engines |
|---|---:|---:|
| FD001 | 100 | 100 |
| FD002 | 260 | 259 |
| FD003 | 100 | 100 |
| FD004 | 249 | 248 |

The FD004 counts above reflect the actual files in use. The accompanying dataset README reports these two counts in reverse order.

The dataset is not included in this repository. Download it separately and extract the files into:

`data/raw/extracted/`

Expected files include the training and test files and the corresponding RUL label files for FD001–FD004.

## Current Progress

### Data loading and validation

- Implemented a loader for training and test trajectories.
- Added validation for column count, finite values, engine identifiers, cycle ordering, and duplicate engine-cycle records.
- Added validation for test RUL labels and their mapping to test engines.
- Checked all four dataset subsets.

### Exploratory analysis

- Generated a plot of `sensor_9` and `sensor_14` for five FD001 training engines.
- Began examining how sensor readings change across operating cycles.

### Tests

- Added automated tests for data loading and validation.
- Current test suite: 17 tests passing.

## Initial Visualization

Sensor measurements across selected FD001 training engines:

![FD001 sensor trajectories](assets/fd001_sensor_trends.png)

This is an initial exploratory plot using five engines. It is not sufficient to establish whether either sensor is useful for RUL prediction.

## Evaluation

Planned evaluation metrics:

- Root Mean Squared Error (RMSE)
- NASA asymmetric scoring function
- Prediction interval coverage
- Mean prediction interval width

Maintenance-related evaluation will be defined when the maintenance simulation is implemented.

## Project Structure

```text
aeroguard-rul/
├── assets/
├── data/
│   └── raw/
├── scripts/
│   ├── plot_sensor_trends.py
│   └── validate_dataset.py
├── src/
│   ├── __init__.py
│   └── data_loader.py
├── tests/
│   └── test_data_loader.py
├── requirements.txt
└── README.md
```

## Setup

Python 3.12 is used for development.

Create and activate a virtual environment:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Place the extracted dataset files in `data/raw/extracted/`.

Run tests:

```powershell
python -m pytest -v
```

Validate the dataset:

```powershell
python .\scripts\validate_dataset.py
```

Generate the sensor plot:

```powershell
python .\scripts\plot_sensor_trends.py
```

## Planned Work

- RUL target construction
- Time-series feature engineering
- Baseline RUL model
- Quantile regression
- Conformal prediction intervals
- Maintenance policy experiments
- Model evaluation

## License

To be determined.

</div>