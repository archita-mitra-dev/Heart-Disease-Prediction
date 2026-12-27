import joblib
import pandas as pd
from sklearn.metrics import make_scorer, recall_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold

from src import config as C
from src.models import candidates
from src.preprocess import features


def main():
    path = C.SPLIT_DIR / "train.csv"
    if not path.exists():
        raise SystemExit("Run python -m scripts.run_phase2 first.")
    train = pd.read_csv(path)
    X, y = features(train), train[C.TARGET]

    cv = RepeatedStratifiedKFold(n_splits=C.CV_FOLDS, n_repeats=C.CV_REPEATS, random_state=C.SEED)
    scoring = {
        "auc": "roc_auc",
        "accuracy": "accuracy",
        "sensitivity": make_scorer(recall_score, pos_label=1),
        "specificity": make_scorer(recall_score, pos_label=0),
    }

    rows, fitted = [], {}
    for name, (pipe, grid) in candidates().items():
        search = GridSearchCV(pipe, grid, scoring=scoring, refit="auc", cv=cv, n_jobs=-1)
        search.fit(X, y)
        i = search.best_index_
        row = {"model": name}
        for metric in scoring:
            row[metric] = search.cv_results_[f"mean_test_{metric}"][i]
        row["auc_std"] = search.cv_results_["std_test_auc"][i]
        row["params"] = str(search.best_params_)
        rows.append(row)
        fitted[name] = search.best_estimator_

    table = pd.DataFrame(rows).sort_values("auc", ascending=False)
    C.REPORT_DIR.mkdir(exist_ok=True)
    table.round(3).to_csv(C.REPORT_DIR / "cv_results.csv", index=False)

    best = table.iloc[0]["model"]
    C.MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(fitted[best], C.MODEL_PATH)
    print(table.round(3).to_string(index=False))
    print(f"\nSaved best model ({best}) to {C.MODEL_PATH}")


if __name__ == "__main__":
    main()
