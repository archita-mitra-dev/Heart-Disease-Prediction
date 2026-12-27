"""Summary tables and plots."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from . import config as C


def _save(ax, name):
    ax.figure.tight_layout()
    ax.figure.savefig(C.REPORT_DIR / name, dpi=120)
    plt.close(ax.figure)


def run(df):
    C.REPORT_DIR.mkdir(exist_ok=True)

    hospitals = df.groupby(C.GROUP)[C.TARGET].agg(patients="size", disease_rate="mean")
    hospitals.round(3).to_csv(C.REPORT_DIR / "hospital_summary.csv")

    missing = df[C.FEATURES].isna().groupby(df[C.GROUP]).mean().T * 100
    missing.round(1).to_csv(C.REPORT_DIR / "missing_by_hospital.csv")

    df[C.NUMERIC].describe().T.round(2).to_csv(C.REPORT_DIR / "numeric_summary.csv")

    ax = hospitals["disease_rate"].plot.bar(rot=0, figsize=(8, 4), title="Disease rate by hospital")
    ax.set_ylim(0, 1)
    _save(ax, "disease_rate.png")

    ax = missing.plot.barh(figsize=(8, 7), title="Missing values (%) by hospital")
    _save(ax, "missing_values.png")

    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for ax, col in zip(axes.ravel(), C.NUMERIC):
        for label, name in [(0, "no disease"), (1, "disease")]:
            ax.hist(df.loc[df[C.TARGET] == label, col].dropna(), bins=20, alpha=0.6, label=name)
        ax.set_title(col)
    axes[0, 0].legend()
    _save(axes[0, 0], "numeric_by_target.png")

    rates = pd.concat(
        {col: df.groupby(col)[C.TARGET].agg(patients="size", disease_rate="mean")
         for col in C.CATEGORICAL},
        names=["feature", "value"],
    )
    rates.round(3).to_csv(C.REPORT_DIR / "categorical_disease_rate.csv")
    return hospitals, missing
