"""Compute SHAP explanations for the saved logistic-regression pipeline.

Run after phases 2-3: python -m scripts.run_shap
SHAP values are in log-odds space and categorical one-hot terms are grouped
back into their original input feature.
"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.special import expit

from src import config as C
from src.preprocess import features


def group_columns(transformed_names):
    groups = {}
    for i, name in enumerate(transformed_names):
        prefix, value = name.split("__", 1)
        raw_feature = value.split("_", 1)[0] if prefix == "cat" else value
        groups.setdefault(raw_feature, []).append(i)
    return groups


def main():
    model = joblib.load(C.MODEL_PATH)
    estimator = model.named_steps["model"]
    prep = model.named_steps["prep"]
    if not hasattr(estimator, "coef_"):
        raise SystemExit("This SHAP script currently expects the saved logistic-regression model.")

    train = pd.read_csv(C.SPLIT_DIR / "train.csv")
    train_x = features(train)
    background = prep.transform(train_x)
    # A compact, deterministic background keeps the reference population clear.
    background = background[: min(100, len(background))]
    explainer = shap.LinearExplainer(estimator, background)
    groups = group_columns(prep.get_feature_names_out())

    global_rows, local_rows = [], []
    all_abs = {name: [] for name in C.MODEL_FEATURES}
    for path in sorted(C.SPLIT_DIR.glob("test_*.csv")):
        hospital = path.stem.removeprefix("test_")
        part = pd.read_csv(path)
        X = features(part)
        transformed = prep.transform(X)
        values = np.asarray(explainer.shap_values(transformed))
        if values.ndim == 3:
            values = values[:, :, 1]

        grouped = {
            feature: values[:, indices].sum(axis=1)
            for feature, indices in groups.items()
        }
        logits = np.asarray(estimator.decision_function(transformed)).reshape(-1)
        scores = expit(logits)
        reconstructed = float(np.asarray(explainer.expected_value).reshape(-1)[0]) + sum(grouped.values())
        error = float(np.max(np.abs(logits - reconstructed)))

        for feature, contribution in grouped.items():
            all_abs[feature].extend(np.abs(contribution).tolist())
            global_rows.append({
                "test_set": hospital,
                "feature": feature,
                "mean_abs_shap_log_odds": float(np.mean(np.abs(contribution))),
                "mean_shap_log_odds": float(np.mean(contribution)),
            })
            for row_index, shap_value in enumerate(contribution):
                local_rows.append({
                    "test_set": hospital,
                    "row_index": row_index,
                    "feature": feature,
                    "feature_value": str(X.iloc[row_index][feature]),
                    "score": float(scores[row_index]),
                    "shap_log_odds": float(shap_value),
                })

        print(f"{hospital}: {len(part)} rows; max SHAP additivity error={error:.2e} log-odds")

    C.REPORT_DIR.mkdir(exist_ok=True)
    global_table = pd.DataFrame(global_rows)
    global_table.to_csv(C.REPORT_DIR / "shap_importance_by_test_set.csv", index=False)
    local_table = pd.DataFrame(local_rows)
    local_table.to_csv(C.REPORT_DIR / "shap_local_explanations.csv", index=False)

    aggregate = pd.DataFrame({
        "feature": list(all_abs),
        "mean_abs_shap_log_odds": [np.mean(all_abs[f]) for f in all_abs],
    }).sort_values("mean_abs_shap_log_odds", ascending=True)
    aggregate.to_csv(C.REPORT_DIR / "shap_global_importance.csv", index=False)
    ax = aggregate.plot.barh(x="feature", y="mean_abs_shap_log_odds", legend=False,
                             figsize=(8, 6), color="#287a70",
                             title="Global SHAP importance across held-out hospitals")
    ax.set_xlabel("Mean absolute SHAP value (log-odds)")
    ax.set_ylabel("Input feature")
    ax.figure.tight_layout()
    ax.figure.savefig(C.REPORT_DIR / "shap_global_importance.png", dpi=150)
    plt.close(ax.figure)

    summary = {
        "explanation_space": "log_odds",
        "baseline_log_odds": float(np.asarray(explainer.expected_value).reshape(-1)[0]),
        "background_rows": int(len(background)),
        "max_additivity_error_log_odds": error,
        "test_rows": int(sum(len(pd.read_csv(p)) for p in C.SPLIT_DIR.glob("test_*.csv"))),
    }
    (C.REPORT_DIR / "shap_metadata.json").write_text(json.dumps(summary, indent=2))
    print("\nMean absolute SHAP (grouped input features):")
    print(aggregate.sort_values("mean_abs_shap_log_odds", ascending=False).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
