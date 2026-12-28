"""
Dense MAISI-style VAE baseline (dense_conv_baseline) features as consumed by the probes.

The features are extracted with features/dense_maisi_extract.py into the cache paths below
(<cache root>/features/dense_maisi/features_and_labels.pkl, see paths.py), on first use by the probes or ahead of time
(list of (latent_2_dim (M,2), flattened latent (1,D), label), in the dataset's file order). The latents are posterior
samples, one fixed-seed draw per case (features/sampling.py; not the imported INSTED cache, see
features/dense_maisi_extract.py).
"""
import pickle

import numpy as np

from representation_learning.datasets.insted import TASK_NAME as INSTED_TASK_NAME
from representation_learning.datasets.topcow import TASK_NAME as TOPCOW_TASK_NAME
from representation_learning.paths import dense_maisi_features_path

DENSE_MAISI_FEATURES_INSTED = dense_maisi_features_path(INSTED_TASK_NAME)
DENSE_MAISI_FEATURES_TOPCOW = dense_maisi_features_path(TOPCOW_TASK_NAME)


def dense_maisi_xy(features_and_labels_list):
    """(x, y) with x = the stacked flattened latents of a (latent_2_dim, flattened latent, label) list."""
    _, dense_features, labels = zip(*features_and_labels_list)
    dense_features = np.concatenate(dense_features, axis=0)
    print(f"Dense MAISI feature shape: {dense_features.shape}")
    return dense_features, np.asarray(labels, dtype=np.int64)


def load_dense_maisi_xy(features_path):
    """(x, y) of an existing (latent_2_dim, flattened latent, label) cache."""
    with open(features_path, "rb") as f:
        return dense_maisi_xy(pickle.load(f))
