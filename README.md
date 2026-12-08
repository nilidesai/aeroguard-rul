# AeroGuard RUL

<div align="justify">

**Uncertainty-Aware Predictive Maintenance for Turbofan Engines**

AeroGuard RUL is an experimental machine learning engineering project focused on predicting the Remaining Useful Life (RUL) of turbofan engines using NASA's C-MAPSS degradation simulation dataset.

The project investigates how predictive uncertainty and risk-aware maintenance decisions can improve conventional RUL prediction systems.

## Objectives

- Build a reproducible turbofan degradation data pipeline.
- Engineer sensor-based time-series features.
- Develop quantile-based RUL prediction models.
- Apply Conformal Prediction to calibrate uncertainty intervals.
- Evaluate prediction accuracy and uncertainty quality.
- Investigate risk-aware maintenance policies.

## Dataset

NASA C-MAPSS Turbofan Engine Degradation Simulation Data Set.

The dataset is not included in this repository. Users must obtain it separately and follow the documented instructions to place the extracted files in `data/raw/`.

## Evaluation Metrics

- Root Mean Squared Error (RMSE)
- NASA Asymmetric Scoring Function
- Prediction Interval Coverage
- Mean Prediction Interval Width
- Maintenance decision cost

## Project Structure

```text
aeroguard-rul/
├── data/
├── src/
├── tests/
├── scripts/
├── assets/
├── requirements.txt
├── README.md
└── .gitignore
```

## Project Status

Early development — repository foundation.

## Reproducibility

Data processing, model training, and evaluation will be implemented as modular, testable components.

## License

To be determined.

</div>