"""Clean, validate, split and standardize the dataset.

Order of steps matters (to avoid data leakage):
  1. keep only the contract features + labels + session/minute (drop meta_* columns)
  2. remove exact duplicate rows         (repeated transmissions of the same minute)
  3. impossible values -> missing         (same VALID_RANGES as the ESP32 firmware)
  4. recompute heat_index_c from ambient temp + humidity (same formula as the ESP32)
  5. drop rows that still have a missing value
  6. split 70 / 15 / 15 BY SESSION (a worker's minutes are strongly correlated:
     splitting rows at random would put almost the same row in train and test),
     stratified by the worst class each session reaches
  7. fit mean/std on the TRAIN split only, apply to all splits

Statistical outlier removal (IQR / z-score) is deliberately NOT used: the extreme
values are exactly the DANGER cases the model must learn.

Run:  python src/preprocess.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from common import CLASSES, FEATURES, VALID_RANGES, heat_index_c

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "heat_stroke_dataset_raw.csv"
OUT_DIR = ROOT / "data" / "processed"
ART = ROOT / "artifacts"


def main():
    df = pd.read_csv(RAW)
    log = {"raw_rows": len(df)}

    df = df[["session_id", "minute"] + FEATURES + ["label_id", "label", "label_now_id"]]

    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    log["duplicates_removed"] = before - len(df)

    invalid = 0
    for col, (lo, hi) in VALID_RANGES.items():
        bad = df[col].notna() & ((df[col] < lo) | (df[col] > hi))
        invalid += int(bad.sum())
        df.loc[bad, col] = np.nan
    log["invalid_values_set_to_missing"] = invalid

    df["heat_index_c"] = heat_index_c(df["ambient_temp_c"], df["humidity_pct"])

    log["missing_values"] = int(df[FEATURES].isna().sum().sum())
    before = len(df)
    df = df.dropna(subset=FEATURES).reset_index(drop=True)
    log["rows_dropped_missing"] = before - len(df)
    log["clean_rows"] = len(df)

    worst = df.groupby("session_id")["label_now_id"].max()
    s_train, s_temp = train_test_split(worst.index, test_size=0.30, stratify=worst, random_state=SEED)
    s_val, s_test = train_test_split(s_temp, test_size=0.50, stratify=worst[s_temp], random_state=SEED)
    train, val, test = (df[df["session_id"].isin(s)] for s in (s_train, s_val, s_test))
    assert not (set(s_train) & set(s_test)) and not (set(s_train) & set(s_val))

    mean = train[FEATURES].mean()
    std = train[FEATURES].std(ddof=0)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ART.mkdir(parents=True, exist_ok=True)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part.to_csv(OUT_DIR / f"{name}_raw.csv", index=False, float_format="%.4f")
        scaled = part.copy()
        scaled[FEATURES] = (part[FEATURES] - mean) / std
        scaled.to_csv(OUT_DIR / f"{name}_scaled.csv", index=False, float_format="%.6f")
        log[f"{name}_rows"] = len(part)
        log[f"{name}_sessions"] = int(part["session_id"].nunique())
        log[f"{name}_class_counts"] = {CLASSES[k]: int(v) for k, v in part["label_id"].value_counts().sort_index().items()}

    scaler = {"features": FEATURES, "mean": [float(m) for m in mean], "std": [float(s) for s in std]}
    (ART / "scaler.json").write_text(json.dumps(scaler, indent=2))
    (ART / "preprocessing_log.json").write_text(json.dumps(log, indent=2))
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
