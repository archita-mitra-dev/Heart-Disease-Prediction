"""Explain the saved model. This reads results only; it changes nothing."""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance

from src import config as C
from src.preprocess import features


def main():
    if not C.THRESHOLD_PATH.exists():
        raise SystemExit("Run python -m scripts.run_phase4 first.")
    model = joblib.load(C.MODEL_PATH)

    est = model.named_steps["model"]
    if hasattr(est, "coef_"):
        coef = pd.Series(est.coef_[0], index=model.named_steps["prep"].get_feature_names_out())
        coef = coef.sort_values(key=abs, ascending=False).round(3)
        coef.rename("coefficient").to_csv(C.REPORT_DIR / "coefficients.csv")
        print("Largest coefficients:\n" + coef.head(8).to_string())

    # Drop in AUC when one input is shuffled, per test set.
    result = {}
    for path in sorted(C.SPLIT_DIR.glob("test_*.csv")):
        part = pd.read_csv(path)
        r = permutation_importance(
            model, features(part), part[C.TARGET], scoring="roc_auc",
            n_repeats=30, random_state=C.SEED,
        )
        result[path.stem.removeprefix("test_")] = pd.Series(r.importances_mean, index=C.MODEL_FEATURES)

    table = pd.DataFrame(result).sort_values("internal", ascending=False).round(3)
    table.to_csv(C.REPORT_DIR / "importance_by_test_set.csv")
    print("\nAUC drop when shuffled:\n" + table.to_string())

    ax = table.plot.barh(figsize=(8, 7), title="Permutation importance (AUC drop)")
    ax.invert_yaxis()
    ax.figure.tight_layout()
    ax.figure.savefig(C.REPORT_DIR / "importance.png", dpi=120)


if __name__ == "__main__":
    main()
