"""Train on one hospital; keep part of it and all the others for testing."""
from sklearn.model_selection import train_test_split

from . import config as C


def make_splits(df):
    home = df[df[C.GROUP] == C.TRAIN_HOSPITAL]
    train, internal = train_test_split(
        home, test_size=C.INTERNAL_TEST_SIZE, stratify=home[C.TARGET], random_state=C.SEED
    )
    splits = {"train": train, "test_internal": internal}
    for name, group in df[df[C.GROUP] != C.TRAIN_HOSPITAL].groupby(C.GROUP):
        splits["test_" + name.lower().replace(" ", "_")] = group
    return splits
