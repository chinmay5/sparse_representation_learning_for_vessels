"""Outer 3-fold cross-validation splits, persisted as JSON (with the sample basenames they index) so every method is
evaluated on the same folds. make_stratified_grouped_kfold_indices gives patient-grouped stratified splits (TopAneu)."""
import json
import os

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold


# The random-forest probes (methods/multiclass.py) select their hyperparameters by a 3-fold CV on
# outer-train with this seed.
RF_INNER_FOLDS = 3
RF_INNER_RANDOM_STATE = 42


def make_stratified_3fold_indices(labels, random_state=42):
    y = np.asarray(labels, dtype=np.int64)
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state)
    folds = []
    for fold_id, (train_idx, val_idx) in enumerate(skf.split(np.zeros_like(y), y)):
        folds.append({"fold": fold_id, "train_idx": train_idx, "val_idx": val_idx})
    return folds


def make_stratified_grouped_kfold_indices(labels, groups, n_splits, random_state=42):
    """Shuffled StratifiedGroupKFold: all samples of a group (e.g. patient id) share a fold, class ratios kept per fold."""
    y = np.asarray(labels, dtype=np.int64)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    folds = []
    for fold_id, (train_idx, val_idx) in enumerate(sgkf.split(np.zeros_like(y), y, groups=np.asarray(groups))):
        folds.append({"fold": fold_id, "train_idx": train_idx, "val_idx": val_idx})
    return folds


def positions_within(indices, train_idx):
    """Positions in train_idx (any order) of the absolute indices, e.g. inner-CV indices -> rows of x[train_idx]."""
    order = np.argsort(train_idx)
    return order[np.searchsorted(train_idx, indices, sorter=order)]


def save_fold_indices(folds, basenames, path):
    """Saves the folds together with the sample basenames (in dataset order) that the indices refer to."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    serializable = {
        "basenames": list(basenames),
        "folds": [
            {"fold": int(f["fold"]), "train_idx": f["train_idx"].tolist(), "val_idx": f["val_idx"].tolist()} for f in folds
        ],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2)


def load_fold_indices(path, basenames):
    """
    Loads the folds; raises if the saved basenames differ from the current dataset's (order included). The datasets list
    their files by an unsorted glob, whose order can differ between machines, and the indices (and the inner holdouts
    drawn from sample positions within a fold) refer to that order: a task's folds are tied to one machine.
    """
    with open(path, "r", encoding="utf-8") as f:
        saved = json.load(f)
    if saved["basenames"] != list(basenames):
        raise ValueError(f"Samples in {path} do not match the current dataset files (or their order).")
    folds = []
    for f in saved["folds"]:
        folds.append(
            {
                "fold": int(f["fold"]),
                "train_idx": np.asarray(f["train_idx"], dtype=np.int64),
                "val_idx": np.asarray(f["val_idx"], dtype=np.int64),
            }
        )
    return folds


def get_or_create_folds(labels, file_list, random_state, splits_path, task):
    """Loads the saved folds, or creates them with task.make_folds and saves them; file_list is in dataset order."""
    basenames = [os.path.basename(p) for p in file_list]
    if os.path.exists(splits_path):
        folds = load_fold_indices(splits_path, basenames)
    else:
        print("Split not found. Generating now")
        folds = task.make_folds(labels, random_state=random_state)
        save_fold_indices(folds, basenames, splits_path)
    print(f"Using split indices: {splits_path}")
    return folds
