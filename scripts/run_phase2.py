import joblib
import numpy as np
import pandas as pd

from src import config as C
from src.preprocess import build_preprocessor, features
from src.split import make_splits


def main():
    if not C.CLEAN_PATH.exists():
        raise SystemExit("Run python -m scripts.run_phase1 first.")
    splits = make_splits(pd.read_csv(C.CLEAN_PATH))

    C.SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    C.PREPROCESSOR_PATH.parent.mkdir(exist_ok=True)

    prep = build_preprocessor().fit(features(splits["train"]))
    for name, part in splits.items():
        part.to_csv(C.SPLIT_DIR / f"{name}.csv", index=False)
        X = prep.transform(features(part))
        assert not np.isnan(X).any(), f"NaN left in {name}"
        print(f"{name:20s} rows={len(part):3d} disease={part[C.TARGET].mean():.2f} columns={X.shape[1]}")

    # Saved for inspection. Phase 3 refits it inside each cross-validation fold.
    joblib.dump(prep, C.PREPROCESSOR_PATH)
    print("Encoded columns:", ", ".join(prep.get_feature_names_out()))


if __name__ == "__main__":
    main()
