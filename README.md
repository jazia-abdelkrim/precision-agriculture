# Precision Agriculture: Part 1 

Mini-project on `precision_agriculture_dataset.csv` (15,000 rows, 32 columns).   
**Students** : SACI Zhour & ABDELKRIM Jazia

**Target:** `environmental_condition`

## How to run

```
pip install -r requirements.txt
python src/make_clean_dataset.py      # from the project root
```
Then run the notebooks in `notebooks/` in order :

| Order | Notebook | Phase | Main outputs |
|---|---|---|---|
| 1 | `01_data_audit.ipynb` | 1. Audit and clean data | `results/eda/` (quality report, class distribution, outliers, plots) |
| 2 | `02_tmp_spa_analysis.ipynb` | 2. Temporal and spatial analysis | `results/eda/` (ACF/PACF, drift, lead-lag, horizon check, spatial diagnostics and decision) |
| 3 | `03_splits.ipynb` | 3. Holdout and cross-validation splits | `splits/` |
| 4 | `04_preprocessing.ipynb` | 4. Fold-safe preprocessing, temporal features, model comparison | see notebook and `src/preprocessing.py` |

## Folder map

```
data/raw/          original dataset (never modified)
data/processed/    data_clean.csv, data_metadata.csv, cleaning_decisions.csv, dataset_manifest.json
notebooks/         the four notebooks above
src/               make_clean_dataset.py (rebuilds data/processed), preprocessing.py, data_audit.py
splits/            all split files and their configs (identical for every group)
results/eda/       EDA, temporal and spatial figures and tables
reports/           report
```

## Phase 1: audit and cleaning

- No missing values, duplicates or impossible values; timestamps are sorted with a constant 30-minute step. All 15,000 rows are kept in their original order.
- The raw file's SHA-256 is stored in `dataset_manifest.json` (`f7129d10677bdce18b177529f482f497e1f37732800eb32ab2415083528beba2`). Every row has a permanent `row_id` (0 to 14999, raw file order).
- **Leakage:** `irrigation_status` = `On` occurs only for `Dry_Stress` (all 3,557 rows), and irrigation amount and flow carry the same signal. These three columns are excluded as predictors and kept in `data_metadata.csv` for audit only.
- **Flag:** the label resembles a threshold rule on `soil_moisture_pct`, `relative_humidity_pct` and `air_temperature_c`. These are real sensor readings and are kept; this explains why classifying the *current* condition is nearly perfect while forecasting is hard (see the horizon check in `results/eda/`).
- Sensor ID, zone and coordinates are moved to `data_metadata.csv`. The clean table has 26 columns (`row_id`, `timestamp`, target, 23 predictors).
- The clean data uses only deterministic rules (`data/processed/cleaning_decisions.csv`). Imputation, scaling, clipping, feature selection and resampling are never fitted on the whole dataset; they are fitted inside each training fold.

## Phase 2: temporal and spatial findings

- **Spatial:** every sensor appears in all five zones, coordinates change on every row, zones overlap, and coordinates predict the target at chance level. Neither `sensor_node_id` nor `field_zone` is a valid physical location, so group folds hold out an identifier, not a place (`splits/spatial_group_decision.md`).
- **Temporal:** sampling is regular; lag and rolling features use a global history because there is one row per timestamp for the whole field.

## Phase 3: splits (`splits/`, notebook `03_splits.ipynb`)

| Split | Setup |
|---|---|
| Development / gap / test | chronological: 11,952 development rows (Jan 1 to Sep 5), a 48-row (24 h) gap (Sep 6), final test = last 3,000 rows (Sep 7 to Nov 8) |
| Stratified K-Fold | development only, 10 folds x 3 repeats, seeds 42, 43, 44 (not a future-prediction test) |
| TimeSeriesSplit | development only, 5 expanding-window folds, 48-row gap |
| Group K-Fold | development only, 5 folds by sensor and 5 folds by zone (holds out IDs/labels only) |

All split files use `row_id`, and Step 11 reads the same shared 10 x 3 file. The final test set evaluates future-time prediction only (it cannot test new-location generalisation) and is used only for the final evaluation. `03_splits.ipynb` ends with checks on the saved files: no overlap, gap respected, no group leakage, and no fold touches the gap or test rows.

## Phase 4: preprocessing and evaluation

- Fold-safe pipeline: all transformations are fitted on training rows only and applied to validation rows; optional resampling happens inside the training pipeline only.
- Options: median, mean or KNN imputation; standard or robust scaling; optional 1st/99th percentile clipping; one-hot encoding of categoricals; temporal features (hour sine/cosine, lags, rolling statistics from past rows only).
- Models and experiments: random forest, histogram gradient boosting, logistic regression, SVM, KNN; experiment families E1 (reference), E2 (imputation), E3 (scaling), E4 (clipping), E5 (temporal features).
- Each fold records macro-F1, weighted F1, accuracy, balanced accuracy, per-class scores and timing; predictions and confusion matrices are saved. Experiments are still to be run and reviewed, so no model-comparison results are reported here yet.
