"""Score one patient:  python predict.py examples/patient.json"""
import json
import sys

import joblib
import numpy as np
import pandas as pd

from src import config as C
from src.preprocess import features


def check(patient):
    unknown = set(patient) - set(C.MODEL_FEATURES)
    if unknown:
        raise ValueError(f"Unknown fields: {sorted(unknown)}")
    row, notes = {}, []
    for col in C.MODEL_FEATURES:
        value = patient.get(col)
        if value is None:
            row[col] = np.nan
            notes.append(f"{col} missing: filled with a typical training value")
        elif col in C.MODEL_CATEGORICAL:
            value = str(value)
            if value not in C.CATEGORIES[col]:
                raise ValueError(f"{col} must be one of {C.CATEGORIES[col]}")
            row[col] = value
        else:
            row[col] = float(value)
            if col in ("chol", "trestbps") and row[col] <= 0:
                raise ValueError(f"{col} must be above 0; leave it out if unknown")
    return row, notes


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    with open(sys.argv[1]) as f:
        row, notes = check(json.load(f))

    train = pd.read_csv(C.SPLIT_DIR / "train.csv")
    for col in C.MODEL_NUMERIC:
        low, high = train[col].min(), train[col].max()
        if row[col] < low or row[col] > high:
            notes.append(f"{col}={row[col]} is outside the training range {low} to {high}")

    model = joblib.load(C.MODEL_PATH)
    cutoffs = json.loads(C.THRESHOLD_PATH.read_text())
    risk = model.predict_proba(features(pd.DataFrame([row])))[0, 1]

    print(f"Model score: {risk:.2f}")
    for name, value in cutoffs.items():
        print(f"  {name} cut-off ({value:.2f}): {'flagged' if risk >= value else 'not flagged'}")
    for note in notes:
        print("Note:", note)
    print("Research and learning only. Not a diagnosis.")


if __name__ == "__main__":
    main()
