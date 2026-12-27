import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, roc_curve

from src import config as C
from src.evaluate import pick_threshold, rates, summary
from src.preprocess import features


def plot_confusion(rows):
    """One matrix per test set (columns) and cut-off (rows)."""
    names = list(dict.fromkeys(r["test_set"] for r in rows))
    cutoffs = list(dict.fromkeys(r["cutoff"] for r in rows))
    fig, axes = plt.subplots(len(cutoffs), len(names), figsize=(3.4 * len(names), 3.4 * len(cutoffs)))
    for r in rows:
        ax = axes[cutoffs.index(r["cutoff"]), names.index(r["test_set"])]
        matrix = np.array([[r["TN"], r["FP"]], [r["FN"], r["TP"]]])
        ConfusionMatrixDisplay(matrix, display_labels=["healthy", "disease"]).plot(
            ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(f"{r['test_set']}\n{r['cutoff']} ({r['value']:.2f})", fontsize=10)
    fig.tight_layout()
    fig.savefig(C.REPORT_DIR / "confusion_matrices.png", dpi=120)
    plt.close(fig)


def main():
    if not C.MODEL_PATH.exists():
        raise SystemExit("Run python -m scripts.run_phase3 first.")
    model = joblib.load(C.MODEL_PATH)

    # Fixed from training data before any test file is opened.
    train = pd.read_csv(C.SPLIT_DIR / "train.csv")
    tuned = pick_threshold(model, features(train), train[C.TARGET])
    C.THRESHOLD_PATH.write_text(json.dumps({"default": 0.5, "high_sensitivity": tuned}, indent=2))

    overall, by_cutoff = [], []
    fig, ax = plt.subplots(figsize=(6, 6))
    for path in sorted(C.SPLIT_DIR.glob("test_*.csv")):
        name = path.stem.removeprefix("test_")
        part = pd.read_csv(path)
        y = part[C.TARGET].to_numpy()
        p = model.predict_proba(features(part))[:, 1]

        overall.append({"test_set": name, **summary(y, p)})
        for label, t in [("default", 0.5), ("high_sensitivity", tuned)]:
            by_cutoff.append({"test_set": name, "cutoff": label, "value": t, **rates(y, p, t)})

        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, label=f"{name} ({overall[-1]['auc']:.2f})")

    plot_confusion(by_cutoff)

    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set(xlabel="False positive rate", ylabel="Sensitivity", title="ROC by test set")
    ax.legend()
    fig.tight_layout()
    fig.savefig(C.REPORT_DIR / "roc_by_hospital.png", dpi=120)

    for rows, name in [(overall, "test_scores.csv"), (by_cutoff, "test_by_cutoff.csv")]:
        table = pd.DataFrame(rows).round(3)
        table.to_csv(C.REPORT_DIR / name, index=False)
        print(table.to_string(index=False), "\n")


if __name__ == "__main__":
    main()
