"""Phase 1 (steps 2, 8, 9): build the shared cleaned dataset reproducibly.

Run from the project root:   python src/make_clean_dataset.py

Reads  : data/raw/precision_agriculture_dataset.csv   (never modified)
Writes : data/processed/data_clean.csv
         data/processed/data_metadata.csv
         data/processed/cleaning_decisions.csv
         data/processed/dataset_manifest.json

Only documented, deterministic rules are applied. NO imputation, scaling,
learned clipping, feature selection or resampling happens here: all of that
is fitted inside each CV fold later.
"""
import hashlib
import json
import platform
from pathlib import Path

import pandas as pd

SCRIPT_VERSION = "1.0"
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "precision_agriculture_dataset.csv"
OUT = ROOT / "data" / "processed"

TARGET = "environmental_condition"
TIME_COL = "timestamp"
LEAKAGE_COLS = ["irrigation_status", "irrigation_amount_l", "water_flow_rate_l_min"]
METADATA_COLS = ["sensor_node_id", "field_zone", "latitude", "longitude"]


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    sha = hashlib.sha256(RAW.read_bytes()).hexdigest()
    df_raw = pd.read_csv(RAW)

    # Rule R1: permanent row_id = 0-based position in the raw file
    df = df_raw.copy()
    df.insert(0, "row_id", range(len(df)))

    predictor_cols = [c for c in df_raw.columns
                      if c not in [TIME_COL, TARGET] + METADATA_COLS + LEAKAGE_COLS]

    data_clean = df[["row_id", TIME_COL, TARGET] + predictor_cols].copy()
    data_metadata = df[["row_id"] + METADATA_COLS + LEAKAGE_COLS].copy()

    # ---- integrity checks ----
    assigned = [TIME_COL, TARGET] + predictor_cols + METADATA_COLS + LEAKAGE_COLS
    assert sorted(assigned) == sorted(df_raw.columns)
    assert data_clean["row_id"].is_unique and len(data_clean) == len(df_raw)
    assert data_clean.isna().sum().sum() == 0
    assert (data_clean[predictor_cols].values == df_raw[predictor_cols].values).all()

    data_clean.to_csv(OUT / "data_clean.csv", index=False)
    data_metadata.to_csv(OUT / "data_metadata.csv", index=False)

    # ---- cleaning_decisions.csv ----
    n_on = int((df_raw["irrigation_status"] == "On").sum())
    n_dry = int((df_raw[TARGET] == "Dry_Stress").sum())
    D = [
     ("R1", "row", "row_id", "create", "Permanent identifier so every split/prediction file can be traced to a raw row.", "row_id unique, 0..%d, raw order preserved" % (len(df) - 1), "fixed"),
     ("R2", "row", "all rows", "keep all 15000 rows, original order", "No duplicates, no missing values, no impossible values were found.", "data_quality_report.csv: 0 full-row duplicates, 0 duplicated timestamps, 0 missing, 0 impossible values", "fixed"),
     ("R3", "column", "irrigation_status", "exclude from predictors", "Directly reveals the target: On occurs only for Dry_Stress.", "crosstab: On=%d rows, all Dry_Stress (=%d); other classes all Off" % (n_on, n_dry), "fixed"),
     ("R4", "column", "irrigation_amount_l", "exclude from predictors", "Zero exactly when irrigation_status is Off, so it carries the same leaked information.", "0 inconsistencies vs irrigation_status; single-column balanced accuracy 0.40 (identical to irrigation_status)", "fixed"),
     ("R5", "column", "water_flow_rate_l_min", "exclude from predictors", "Same as irrigation_amount_l.", "0 inconsistencies vs irrigation_status; single-column balanced accuracy 0.40", "fixed"),
     ("R6", "column", "sensor_node_id, field_zone, latitude, longitude", "move to data_metadata.csv (not predictors)", "Grouping/audit information. Sensor IDs and zones are not stable physical locations.", "every sensor appears in all 5 zones; coordinates differ on every row; zones share the same bounding box", "fixed"),
     ("R7", "column", "soil_moisture_pct, air_temperature_c, relative_humidity_pct", "keep (flagged)", "Legitimate sensor readings available at prediction time, but the target looks like a threshold rule on them.", "depth-3 decision tree reproduces the class structure; depth-6 tree ~0.99 balanced accuracy", "fixed"),
     ("R8", "value", "numeric predictors with extreme values (rainfall_mm, wind_speed_m_s, ...)", "keep, no deletion", "Extreme values are plausible events (rain, wind) and no rule justifies removal.", "outlier_candidates.csv (IQR / Z-score flags only)", "fixed"),
     ("R9", "value", "columns piled on min/max (battery 100, soil_moisture 10, ...)", "keep unchanged", "Likely sensor/synthetic limits; changing them would be an undocumented rule.", "data_quality_report.csv, values_at_min_max", "fixed"),
     ("R10", "column", "solar_radiation_w_m2, light_intensity_lux, evapotranspiration_mm, air/soil temperature", "keep (highly correlated)", "Correlation alone is not a reason to remove a feature; decide inside CV if needed.", "|r| 0.82-0.99", "fixed"),
     ("R11", "target", TARGET, "keep as is, no resampling", "Class imbalance (ratio 10.55) is handled later inside training folds only.", "class_distribution.csv", "fixed"),
     ("R12", "column", "timestamp", "keep as text, parse downstream", "Parsing is deterministic; stored unchanged to avoid format drift.", "all 15000 values parse; regular 30-min interval", "fixed"),
     ("L1", "column", "missing-value imputation", "NOT applied here", "No missing values now; any imputer must be fitted on each training fold.", "0 missing values", "learned (inside CV)"),
     ("L2", "column", "scaling / encoding / outlier clipping / feature selection / PCA / resampling", "NOT applied here", "Data-dependent operations are fitted on training folds only (leakage prevention).", "PDF Step 9", "learned (inside CV)"),
    ]
    pd.DataFrame(D, columns=["rule_id", "scope", "column_or_rows", "action", "reason", "evidence", "fixed_or_learned"]) \
      .to_csv(OUT / "cleaning_decisions.csv", index=False)

    # ---- dataset_manifest.json ----
    ts = pd.to_datetime(data_clean[TIME_COL])
    steps = ts.diff().dropna().value_counts()
    manifest = {
        "source_file": RAW.name,
        "source_sha256": sha,
        "n_rows": int(len(data_clean)),
        "n_raw_columns": int(df_raw.shape[1]),
        "data_clean_columns": list(data_clean.columns),
        "data_metadata_columns": list(data_metadata.columns),
        "target": TARGET,
        "classes": {k: int(v) for k, v in df_raw[TARGET].value_counts().items()},
        "predictors": {"numeric": [c for c in predictor_cols if df_raw[c].dtype != "object" and df_raw[c].dtype != "string"],
                       "categorical": [c for c in predictor_cols if df_raw[c].dtype == "object" or df_raw[c].dtype == "string"]},
        "excluded_leakage_columns": LEAKAGE_COLS,
        "row_id_definition": "0-based position of the row in the raw CSV (header excluded); unique and never changed",
        "timestamp_column": TIME_COL,
        "timestamp_range": [str(ts.min()), str(ts.max())],
        "timestamp_frequency": "30min",
        "timestamp_frequency_check": {str(k): int(v) for k, v in steps.items()},
        "script": "src/make_clean_dataset.py",
        "script_version": SCRIPT_VERSION,
        "python": platform.python_version(),
        "pandas": pd.__version__,
    }
    (OUT / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2))
    return data_clean, data_metadata


if __name__ == "__main__":
    c, m = build()
    print("data_clean", c.shape, "| data_metadata", m.shape)