# AeroGuard RUL
[![tests](https://github.com/nilidesai/aeroguard-rul/actions/workflows/ci.yml/badge.svg)](https://github.com/nilidesai/aeroguard-rul/actions/workflows/ci.yml)

<div align="justify"> 

**Predicting when a turbofan engine will fail, and how sure we can be about it.**
 
AeroGuard RUL is a machine learning project on NASA's C-MAPSS turbofan degradation data. The goal is to predict an engine's Remaining Useful Life (RUL) and attach calibrated uncertainty to each prediction, so that maintenance decisions can be based on risk rather than a single number.
 
> **Status: early stage.** The data pipeline, validation, target analysis, operating-condition normalization and sensor screening are done and tested. Baseline models with history features are scored on FD001 (see [Findings](#5-first-baseline-results-on-fd001) and section 7). Stronger models and uncertainty estimation are next (see the [Roadmap](#roadmap)).
 
## Why this project
 
A point estimate such as "this engine has 40 cycles left" is hard to act on. Maintenance teams need to know how wrong that estimate might be. Planned work here is to compare quantile regression and conformal prediction for building prediction intervals, then test how those intervals change maintenance decisions in a simulation.
 
## What's done so far
 
- **Validated data loader** for all four C-MAPSS subsets (FD001-FD004). Checks column count, finite values, engine IDs, cycle ordering, duplicate engine-cycle rows, and the mapping from test engines to RUL labels.
- **RUL target construction** with both uncapped and capped (default 125 cycles) targets.
- **Target analysis** of RUL distributions and the impact of capping, across all subsets.
- **Per-operating-condition normalization** for the multi-condition subsets (FD002, FD004), fit on training data only.
- **Sensor screening** for all four subsets: constant-sensor detection and within-engine trend strength.
- **Baseline models on FD001**: a predict-the-average floor, ridge regression and gradient boosting, scored with RMSE and the NASA score on held-out training engines and on the official test set.
- **Error-direction analysis** of the baselines: how often and by how much each model predicts late, and which test engines drive the NASA score.
- **Rolling history features**: a trailing mean and a trailing change per sensor, computed per engine from past cycles only, tested against future leakage.
- **Test-like validation and multi-seed comparison**: validation rows are cut at random cycles like the test set, and settings are compared across five splits.
- **152 automated tests**, none of which need the dataset, run on every push through GitHub Actions.
 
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

### 5. First baseline results on FD001

Three simple models were fit on 80 training engines and scored on 20 held-out engines (split by engine, seed 42) and on the official test set, which is each of the 100 test engines at its last recorded cycle. Inputs are the 15 sensors that vary in FD001. The target is RUL capped at 125, and predictions are clipped to the range 0 to 125. The models see only the current cycle's readings, with no history.

| Model | Validation RMSE | Test RMSE (clipped labels) | Test RMSE (raw labels) | Test NASA score (raw labels) |
|---|---:|---:|---:|---:|
| Predict the average | 41.59 | 41.86 | 43.00 | 32,772 |
| Ridge regression | 20.89 | 20.55 | 21.66 | 1,281 |
| Gradient boosting | 17.99 | 17.94 | 18.83 | 1,480 |

- Both real models cut the error by more than half compared with predicting the average.
- Gradient boosting has the lower RMSE, but ridge has the lower NASA score. Section 6 looks at why.
- Validation and test RMSE are close for each model, which suggests the split is not flattering the results. This is one split and one seed, so small gaps should not be over-read.
- Test labels are scored two ways because the models predict a capped RUL while NASA publishes uncapped labels. Full numbers are in `assets/baseline_results_FD001.csv`.
- Not done yet: tuning, FD002 to FD004, and any comparison with published results. History-based features are tested in section 7.

### 6. Why the two metrics disagree

The first guess was that boosting makes more or larger late predictions. The data does not support that. Errors below are predicted minus true RUL, so positive means late, and are scored against raw labels on the 100 test engines.

| | Ridge | Gradient boosting |
|---|---:|---:|
| Engines predicted late | 57% | 56% |
| Mean late error (cycles) | 18.3 | 14.8 |
| Mean early error (cycles) | -16.3 | -12.0 |
| Largest late error (cycles) | 60.4 | 61.1 |
| Share of NASA score from late predictions | 83% | 91% |

Boosting is late about as often as ridge and is more accurate on average, so the difference comes from a few engines. The NASA penalty grows exponentially with late error, so three engines account for 70% of boosting's score (about 1,040 of 1,480), against 48% of ridge's (about 620 of 1,281).

- Engine 41 is the worst case for both models: true RUL 18, predicted about 79 by each.
- Boosting also predicts about 120 for engines 79 and 27, which have true RUL of 63 and 66. Ridge is off by about 36 cycles on engine 27 and does not appear in its top eight for engine 79.
- Setting each model's three worst engines aside, boosting's remaining score is roughly 440 and ridge's roughly 660. These are approximate, worked from rounded figures.
- Both models lean late on average (+3.4 for ridge, +3.0 for boosting), which is the costly direction in maintenance.

This is one split, one seed and one test set, and two engines decide the gap, so it does not show that either model is better. Likely reasons, not yet tested: single-cycle inputs give no view of an engine's history, so mid-life engines can look healthy. History-based features are the next step. Tables are in `assets/baseline_error_analysis_FD001.csv` and `assets/baseline_worst_engines_FD001.csv`.

### 7. Does recent history help?

Each sensor got two extra features: its mean over a trailing window of cycles, and its change over that window. They use only the current and earlier cycles of the same engine, and a test checks that changing a later row never changes an earlier feature.

Two changes were needed to judge this fairly. First, the validation set was rebuilt to look like the test set. The test scores one row per engine, cut at some cycle before failure, while the old validation scored every row, mostly easy early-life ones. The new truncated validation draws 5 random cut points per held-out engine and scores only those rows. Second, everything was repeated over five seeds, each giving a different validation split. The window is chosen by RMSE on the truncated validation and never on the test set.

| History window (cycles) | Ridge validation | Ridge test | Boosting validation | Boosting test |
|---|---:|---:|---:|---:|
| none | 22.30 | 21.47 | 20.46 | 18.55 |
| 5 | 21.79 | 21.57 | 20.25 | 18.71 |
| 15 | 21.39 | 20.12 | 20.32 | 18.44 |
| 30 | 20.89 | 18.32 | 19.40 | 17.03 |
| 50 | 19.84 | 18.83 | 17.26 | 16.49 |
| 75 | 19.35 | 16.95 | 16.50 | 15.06 |
| 100 | 19.24 | 17.48 | 16.20 | 16.11 |
| 150 | 19.54 | 17.77 | 16.07 | 16.36 |

RMSE in cycles, mean over five seeds. Validation is the truncated validation; test uses raw labels.

- **History helps, but only with long windows.** Windows of 5 to 15 cycles changed little, which is why an earlier single-split look at them suggested history did not matter. The gain appears from about 30 cycles and levels off between 75 and 150.
- **The window is fixed at 100 cycles** for both models, in the middle of that plateau. Test RMSE falls from 21.47 to 17.48 for ridge and from 18.55 to 16.11 for boosting, and the NASA score from about 1,150 to 465 and from about 1,010 to 394. Window 75 scores better on test for both models, but choosing it for that reason would be selecting on the test set.
- **The gain is larger than the noise from splitting.** Validation RMSE varies by 1.4 to 2 cycles across seeds, depending on which engines are held out, while test RMSE varies by 0.1 to 0.9. It is still one fixed test set of 100 engines.
- **The costliest errors changed.** At window 100, for the seed-42 split, engines 41, 37 and 18 (true RUL 18, 21 and 28) are no longer among the eight highest-penalty engines for either model. The largest late error falls from 60 to 36 cycles for ridge and from 61 to 40 for boosting. Late predictions now cause 56% of ridge's score (83% before) and 44% of boosting's (91% before), and boosting leans early (mean error -2.8, late for 42% of engines).
- **Some errors remain.** Engine 15 (true RUL 83) is predicted at about 118 to 123 cycles in every configuration tried. The largest remaining errors are early predictions for engines with a long life left, such as engines 12 and 13. Some early errors on engines above the 125-cycle cap are built in, since predictions cannot exceed 125.

Limits: the engine-level results come from one split, and engine rankings change with the seed. With windows of 100 to 150 cycles, most rows have their whole history inside the window, so the features are close to the mean and total change since the engine started. Whether the models mostly learn engine age has not been tested. Results are in `assets/window_comparison_*_FD001.csv`, `assets/baseline_results_FD001_window*.csv` and `assets/baseline_*_FD001_window100.*`.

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
- [x] Error-direction analysis of the baselines
- [x] Rolling-window history features, with test-like validation and a multi-seed comparison (FD001)
- [x] Baseline RUL models on FD001, with an engine-wise train/validation split to avoid leakage
- [ ] Baselines on FD002 to FD004 (the per-condition scaler is already built)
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
│   ├── screen_sensors.py
│   ├── train_baseline.py
│   ├── analyze_baseline_errors.py
│   └── compare_windows.py
├── src/
│   ├── data_loader.py         # Loading and validation
│   ├── target_engineering.py  # RUL target construction
│   ├── rul_analysis.py        # RUL distribution statistics
│   ├── cap_analysis.py        # Cap impact statistics
│   ├── operating_conditions.py # Operating-condition labels and scaler
│   ├── sensor_screening.py    # Sensor variability and trend screening
│   ├── features.py            # Feature selection, last-cycle rows, history features
│   ├── splits.py              # Engine-wise train/validation split
│   ├── metrics.py             # RMSE and NASA score
│   ├── error_analysis.py      # Error direction and worst-engine analysis
│   ├── comparison.py          # Multi-seed comparison of history windows
│   └── baseline.py            # Baseline models and evaluation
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
python scripts/train_baseline.py              # add --subset FD002 or --history-window 5
python scripts/analyze_baseline_errors.py     # add --history-window 100
python scripts/compare_windows.py
```
 
## License
 
To be added.

</div>