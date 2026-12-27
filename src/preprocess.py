"""Imputing, scaling and encoding. Fit on training rows only."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config as C


def features(df):
    """Model inputs only, with categories as text and blanks as NaN."""
    X = df[C.MODEL_FEATURES].copy()
    for col in C.MODEL_CATEGORICAL:
        X[col] = X[col].astype(object).where(X[col].notna(), np.nan)
        X[col] = X[col].map(str, na_action="ignore")
    return X


def build_preprocessor():
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(categories=[C.CATEGORIES[c] for c in C.MODEL_CATEGORICAL],
                                 handle_unknown="ignore", drop="if_binary", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric, C.MODEL_NUMERIC),
        ("cat", categorical, C.MODEL_CATEGORICAL),
    ])
