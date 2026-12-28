"""Flattening of cached dense feature grids into (N, D) probe matrices."""
import numpy as np

from representation_learning.features.sparse_vae import get_sparse_features_and_labels


def build_probe_features(dense_features, voxel_grid_size):
    dense_arr = np.stack(dense_features, axis=0).astype(np.float32)  # (N,X,Y,Z,C)
    expected = tuple(int(v) for v in voxel_grid_size)
    if dense_arr.ndim != 5 or tuple(dense_arr.shape[1:4]) != expected:
        raise ValueError(
            f"Expected dense features shape (N,{expected[0]},{expected[1]},{expected[2]},C), got {dense_arr.shape}"
        )
    full_arr = dense_arr.reshape(dense_arr.shape[0], -1)
    return full_arr


def load_probe_xy(checkpoint_path, dataset, voxel_grid_size, cache_path):
    """(x, y) for the RF probe from the cached (dense_grid, label) list of our sparse VAE, extracted into cache_path on first use."""
    features_and_labels_list = get_sparse_features_and_labels(checkpoint_path, dataset, voxel_grid_size, cache_path)
    dense_features, labels = zip(*features_and_labels_list)
    x = build_probe_features(dense_features, voxel_grid_size=voxel_grid_size)
    y = np.asarray(labels, dtype=np.int64)
    return x, y
