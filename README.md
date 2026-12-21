# AeroGuard RUL
[![tests](https://github.com/nilidesai/aeroguard-rul/actions/workflows/ci.yml/badge.svg)](https://github.com/nilidesai/aeroguard-rul/actions/workflows/ci.yml)

<div align="justify"> 

**Predicting when a turbofan engine will fail, and how sure we can be about it.**
 
AeroGuard RUL is a machine learning project on NASA's C-MAPSS turbofan degradation data. The goal is to predict an engine's Remaining Useful Life (RUL) and attach calibrated uncertainty to each prediction, so that maintenance decisions can be based on risk rather than a single number.
 
> **Status: early stage.** The data pipeline, validation, target analysis, operating-condition normalization and sensor screening are done and tested. Modeling and uncertainty estimation are next (see the [Roadmap](#roadmap)). No model results are claimed yet.
 
## Why this project
 
A point estimate such as "this engine has 40 cycles left" is hard to act on. Maintenance teams need to know how wrong that estimate might be. Planned work here is to compare quantile regression and conformal prediction for building prediction intervals, then test how those intervals change maintenance decisions in a simulation.
 
## What's done so far
 
- **Validated data loader** for all four C-MAPSS subsets (FD001-FD004). Checks column count, finite values, engine IDs, cycle ordering, duplicate engine-cycle rows, and the mapping from test engines to RUL labels.
- **RUL target construction** with both uncapped and capped (default 125 cycles) targets.
- **Target analysis** of RUL distributions and the impact of capping, across all subsets.
- **Per-operating-condition normalization** for the multi-condition subsets (FD002, FD004), fit on training data only.
- **Sensor screening** for all four subsets: constant-sensor detection and within-engine trend strength.
- **50 automated tests**, none of which need the dataset, run on every push through GitHub Actions.
 
## Findings so far
 
### 1. RUL ranges differ a lot between subsets
 
| Subset | Engines | Rows | Max RUL | Median RUL | Mean RUL |
|---|---:|---:|---:|---:|---:|
| FD001 | 100 | 20,631 | 361 | 103 | 107.8 |
| FD002 | 260 | 53,759 | 377 | 103 | 108.2 |
| FD003 | 100 | 24,720 | 524 | 123 | 138.1 |
| FD004 | 249 | 61,249 | 542 | 122 | 133.3 |
 
![RUL distributions by subset](assets/rul_distribution.png)
 
### 2. A 125-cycle RUL cap changes a large share of the training targets
 
Capping RUL is a common choice because early-life readings carry little degradation signal. Here is how much it changes the targets:
 
| Subset | Rows capped | Mean RUL, uncapped to capped |
|---|---:|---:|
| FD001 | 38.9% | 107.8 to 86.8 |
| FD002 | 39.1% | 108.2 to 86.9 |
| FD003 | 49.0% | 138.1 to 93.1 |
| FD004 | 48.8% | 133.3 to 93.0 |
 
Every engine in every subset is affected, and nearly half of the FD003/FD004 rows are capped. The cap is therefore a modeling decision with real consequences. It will be treated as a tunable choice, not a fixed constant, once the baseline exists.
 
### 3. First look at sensor behavior
 
![FD001 sensor trajectories](assets/fd001_sensor_trends.png)
 
This plot covers five engines and two sensors. It is only a first look and does not establish which sensors are useful. See the sensor screening results below.
 
### 4. Sensor screening

Every sensor was checked for variability and for its within-engine trend (the average Spearman correlation between the sensor and the cycle number, taken per engine).

FD002 and FD004 mix six operating conditions, which change raw sensor values far more than degradation does. Their sensors were standardized within each condition before screening. FD001 and FD003 use raw values.

| Subset | Constant sensors | Strongest trends (sign shows direction) |
|---|---|---|
| FD001 | 6: sensors 1, 5, 10, 16, 18, 19 | 11 (+0.81), 12 (-0.78), 4 (+0.77), 7 (-0.75), 15 (+0.71) |
| FD002 (normalized) | 4: sensors 1, 5, 18, 19 | 11 (+0.79), 4 (+0.73), 15 (+0.72), 17 (+0.62), 2 (+0.61) |
| FD003 | 5: sensors 1, 5, 16, 18, 19 | 11 (+0.78), 8 (+0.77), 13 (+0.77), 4 (+0.74), 10 (+0.70) |
| FD004 (normalized) | 4: sensors 1, 5, 18, 19 | 11 (+0.78), 4 (+0.71), 17 (+0.63), 9 (+0.60), 3 (+0.60) |

![Sensor trend strength](assets/sensor_screening.png)

- Sensors 1, 5, 18 and 19 are constant in all four subsets and carry no information.
- Sensor 11 has the strongest trend in every subset, and sensor 4 is in the top five of every subset.
- Which other sensors rank highly, and which sensors are constant, varies by subset. For example, sensor 10 is constant only in FD001, and sensor 16 is constant in FD001 and FD003 but not in FD002 or FD004. A sensor list chosen on one subset does not transfer cleanly to another.
- Trends are weaker in the normalized multi-condition subsets (top values about 0.6 to 0.8) than in FD001.
- A strong trend does not by itself make a sensor a good predictor. This is a screening step, and the baseline model will test which sensors actually help.
- For this exploratory screening, the per-condition statistics were computed on each subset's full training set. The modeling pipeline will fit them on the training split only.

Full per-sensor results are in `assets/sensor_screening_FD00*.csv`.

## Dataset
 
**NASA C-MAPSS Turbofan Engine Degradation Simulation** (Saxena, Goebel, Simon and Eklund, "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation", PHM 2008), available from NASA's Prognostics Center of Excellence data repository.
 
Each record has an engine ID, a cycle number, three operational settings and 21 sensor readings.
 
| Subset | Training engines | Test engines |
|---|---:|---:|
| FD001 | 100 | 100 |
| FD002 | 260 | 259 |
| FD003 | 100 | 100 |
| FD004 | 249 | 248 |
 
The dataset's own README lists the FD004 counts in reverse order. The counts above match the actual files.
 
The data is not included in this repository. Download it and extract the files into `data/raw/extracted/`.
 
## Roadmap
 
- [x] Data loading and validation
- [x] RUL target construction (uncapped and capped)
- [x] Target distribution and cap-impact analysis
- [x] Per-operating-condition normalization and sensor screening for all four subsets
- [ ] Time-series feature engineering
- [ ] Baseline RUL model, with an engine-wise train/validation split to avoid leakage
- [ ] Quantile regression intervals
- [ ] Conformal prediction intervals
- [ ] Maintenance policy simulation
 
**Planned evaluation:** RMSE, the NASA asymmetric score, prediction interval coverage and mean interval width.
 
## Project structure
 
```text
aeroguard-rul/
├── .github/workflows/         # CI: runs the tests on every push
├── assets/                    # Generated plots and summary tables
├── data/raw/                  # Dataset goes here (not tracked)
├── scripts/
│   ├── validate_dataset.py
│   ├── plot_sensor_trends.py
│   ├── analyze_rul_distribution.py
│   ├── analyze_rul_cap_impact.py
│   └── screen_sensors.py
├── src/
│   ├── data_loader.py         # Loading and validation
│   ├── target_engineering.py  # RUL target construction
│   ├── rul_analysis.py        # RUL distribution statistics
│   ├── cap_analysis.py        # Cap impact statistics
│   ├── operating_conditions.py # Operating-condition labels and scaler
│   └── sensor_screening.py    # Sensor variability and trend screening
├── tests/
├── pyproject.toml
├── requirements.txt
└── README.md
```
 
## Quick start
 
Requires Python 3.12.
 
```bash
python -m venv venv
source venv/bin/activate        # Windows PowerShell: .\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt   # installs the project in editable mode
python -m pytest -v
```
 
After placing the dataset in `data/raw/extracted/`:
 
```bash
python scripts/validate_dataset.py
python scripts/analyze_rul_distribution.py
python scripts/analyze_rul_cap_impact.py
python scripts/plot_sensor_trends.py
python scripts/screen_sensors.py
```
 
## License
 
To be added.

</div>