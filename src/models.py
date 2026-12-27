"""Candidate models and their small search grids."""
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from . import config as C
from .preprocess import build_preprocessor


def candidates():
    specs = {
        "baseline": (DummyClassifier(strategy="prior"), {}),
        "logistic_regression": (
            LogisticRegression(max_iter=2000),
            {"model__C": [0.01, 0.1, 1, 10]},
        ),
        "random_forest": (
            RandomForestClassifier(n_estimators=300, random_state=C.SEED),
            {"model__max_depth": [3, 5, None], "model__min_samples_leaf": [3, 10]},
        ),
        "gradient_boosting": (
            GradientBoostingClassifier(random_state=C.SEED),
            {"model__n_estimators": [50, 150], "model__learning_rate": [0.02, 0.1],
             "model__max_depth": [1, 2]},
        ),
        "xgboost": (
            XGBClassifier(eval_metric="logloss", subsample=0.8, colsample_bytree=0.8,
                          random_state=C.SEED, n_jobs=1),
            {"model__n_estimators": [50, 150], "model__learning_rate": [0.02, 0.1],
             "model__max_depth": [1, 2]},
        ),
    }
    # Preprocessing sits inside the pipeline so each fold fits its own.
    return {
        name: (Pipeline([("prep", build_preprocessor()), ("model", model)]), grid)
        for name, (model, grid) in specs.items()
    }
