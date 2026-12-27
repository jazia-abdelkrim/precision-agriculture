import json, os
from pathlib import Path
import numpy as np, pandas as pd

DYNAMIC = ["air_temperature_c", "relative_humidity_pct", "soil_moisture_pct", "soil_temperature_c",
           "solar_radiation_w_m2", "rainfall_mm", "leaf_wetness_pct", "evapotranspiration_mm"]
ROLL = (6, 48)          # 3 h and 24 h windows (in rows); regular 30-min axis was verified in Phase 2


def build_temporal_features(df, cols=DYNAMIC, ts="timestamp"):
    df = df.sort_values([ts, "row_id"]).reset_index(drop=True)
    h = df[ts].dt.hour + df[ts].dt.minute / 60
    out = {"row_id": df["row_id"], "hour_sin": np.sin(2 * np.pi * h / 24), "hour_cos": np.cos(2 * np.pi * h / 24)}
    for c in cols:
        past = df[c].shift(1)                                  # value of the previous row: never the current one
        out[f"{c}_lag1"], out[f"{c}_lag2"] = past, df[c].shift(2)
        out[f"{c}_rmean{ROLL[0]}"] = past.rolling(ROLL[0], min_periods=ROLL[0]).mean()
        out[f"{c}_rstd{ROLL[0]}"] = past.rolling(ROLL[0], min_periods=ROLL[0]).std()
        out[f"{c}_rmean{ROLL[1]}"] = past.rolling(ROLL[1], min_periods=ROLL[1]).mean()
    return pd.DataFrame(out)


def selftest(df):
    """Changing the FUTURE must not change any feature of an earlier row."""
    i = len(df) // 2
    a = build_temporal_features(df)
    d2 = df.sort_values(["timestamp", "row_id"]).reset_index(drop=True).copy()
    d2.loc[i + 1:, DYNAMIC] = 1e9
    b = build_temporal_features(d2)
    assert a.iloc[: i + 1].equals(b.iloc[: i + 1]), "future information leaks into features!"
    return True


if __name__ == "__main__":
    ROOT = Path(os.environ.get("P4_ROOT", Path.cwd().parent))
    clean = pd.read_csv(ROOT / "data/processed/data_clean.csv", parse_dates=["timestamp"])
    assert selftest(clean)
    feats = build_temporal_features(clean)
    feats.to_csv(ROOT / "data/processed/temporal_features.csv", index=False)
    manifest = {
        "source_columns": DYNAMIC, "feature_count": feats.shape[1] - 1,
        "formulas": {"hour_sin": "sin(2*pi*(hour+minute/60)/24)", "hour_cos": "cos(2*pi*(hour+minute/60)/24)",
                     "lag1/lag2": "value 1 / 2 rows earlier",
                     f"rmean/rstd": f"mean/std of the previous {ROLL[0]} rows (shifted by 1); rmean{ROLL[1]} = previous {ROLL[1]} rows"},
        "lag_direction": "past only (shift >= 1); the current row and the target are never used",
        "grouping": "global field-level series (consecutive rows are different sensors)",
        "boundary_handling": f"first {max(ROLL)} rows have NaN; NaNs are imputed INSIDE each training fold, no rows are dropped",
        "availability_assumption": "at prediction time every earlier row is known; validation rows may use the last training rows as history",
        "selftest_future_leak": "passed"}
    (ROOT / "data/processed/temporal_feature_manifest.json").write_text(json.dumps(manifest, indent=2))
    print("saved", feats.shape)