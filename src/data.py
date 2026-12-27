"""Load, validate and clean the raw file. No imputation here (see Phase 2)."""
import numpy as np
import pandas as pd

from . import config as C


def load_raw(path=C.RAW_PATH):
    df = pd.read_csv(path)
    expected = set(C.FEATURES + C.NOT_FEATURES)
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if df["id"].duplicated().any():
        raise ValueError("Patient ids are not unique")
    if not df["num"].isin(range(5)).all():
        raise ValueError("num must be between 0 and 4")
    return df


def clean(df):
    out = df.copy()
    # A reading of 0 is impossible for these, so it means "not recorded".
    for col in ["chol", "trestbps"]:
        out[col] = out[col].replace(0, np.nan)
    out[C.TARGET] = (out["num"] > 0).astype(int)
    return out
