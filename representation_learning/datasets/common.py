"""
Volume loading, the sparse-coords pickle cache (and densifying cached coords), the case datasets (sparse occupancy for the
VAE encoders, dense masks for the MONAI baselines), the frozen-feature dataset and the collate helper shared by the tasks.
"""
import os
import pickle

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm


def load_seg_xyz(path):
    """Binary segmentation as a uint8 (X,Y,Z) array."""
    nift_volume = nib.load(path)
    gt = nift_volume.get_fdata().astype(np.uint8)  # (Z,Y,X)
    return gt.transpose(2, 1, 0)  # (X,Y,Z)


def sparse_occupancy_from_grid(gt):
    """Occupied voxel coordinates (K,3) and their all-ones occupancy (K,1)."""
    input_sparse_index = np.argwhere(gt > 0).astype(np.int32)
    input_index = torch.from_numpy(input_sparse_index).long()  # (K_in,3)
    input_occ = torch.ones((input_index.shape[0], 1), dtype=torch.float32)
    return input_index.int(), input_occ.float()


def load_or_build_sparse_coords(files, cache_path):
    """
    {file: (K,3) int32 occupied-voxel coords of the full-resolution segmentation}, pickled at cache_path.
    Reloading the NIfTI volumes every epoch would dominate the training time of the dense full-resolution baselines.
    """
    if os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            return pickle.load(f)
    print("Building the sparse coords cache now")
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    coords = {file: np.argwhere(load_seg_xyz(file) > 0).astype(np.int32) for file in tqdm(files)}
    with open(cache_path, "wb") as f:
        pickle.dump(coords, f, protocol=pickle.HIGHEST_PROTOCOL)
    return coords


def dense_grid_from_coords(coords, vol_size):
    """(1,X,Y,Z) uint8 binary mask of size vol_size with ones at the (K,3) occupied-voxel coords."""
    grid = np.zeros(vol_size, dtype=np.uint8)
    grid[coords[:, 0], coords[:, 1], coords[:, 2]] = 1
    return torch.from_numpy(grid).unsqueeze(0)


def check_volume_sizes(files, vol_size):
    """Raises unless every NIfTI (stored (Z,Y,X), see load_seg_xyz) has the (X,Y,Z) size vol_size; reads headers only."""
    for file in files:
        size = tuple(nib.load(file).shape[::-1])
        if size != tuple(vol_size):
            raise ValueError(f"{file} has (X,Y,Z) size {size}, expected {tuple(vol_size)}")


def custom_collate_fn(batch):
    collated = {
        "dense_grid": torch.stack([item["dense_grid"] for item in batch], dim=0),
        "filename": [item["filename"] for item in batch],
        "label": torch.tensor([item["label"] for item in batch], dtype=torch.int64),
    }
    return collated


class CaseEncodingDataset(Dataset):
    """
    Items {"coords", "sparse_occupancy", "label"} of the cases in the given order: the occupied voxels (K,3) in (X,Y,Z) of
    the sparse coords cache with all-ones occupancy, as sparse_occupancy_from_grid gives them for the NIfTI mask.
    labels: (N,) class index, indexed like mask_paths.
    """

    def __init__(self, mask_paths, labels, coords_by_path):
        self.mask_paths = mask_paths
        self.labels = labels
        self.coords_by_path = coords_by_path

    def __len__(self):
        return len(self.mask_paths)

    def __getitem__(self, idx):
        coords = torch.from_numpy(self.coords_by_path[self.mask_paths[idx]])
        return {
            "coords": coords,
            "sparse_occupancy": torch.ones((len(coords), 1), dtype=torch.float32),
            "label": self.labels[idx],
        }


class DenseMaskDataset(Dataset):
    """
    Items {"dense_grid", "filename", "label"} of the cases in the given order: "dense_grid" is the (1,X,Y,Z) uint8 binary
    mask of size vol_size densified from the sparse coords cache, i.e. exactly the full-resolution voxels (no resizing: any
    reduction happens inside the model). The NIfTI headers are checked against vol_size.
    """

    def __init__(self, mask_paths, labels, coords_by_path, vol_size):
        check_volume_sizes(mask_paths, vol_size)
        self.mask_paths = mask_paths
        self.labels = labels
        self.coords_by_path = coords_by_path
        self.vol_size = tuple(vol_size)

    def __len__(self):
        return len(self.mask_paths)

    def __getitem__(self, idx):
        path = self.mask_paths[idx]
        return {
            "dense_grid": dense_grid_from_coords(self.coords_by_path[path], self.vol_size),  # (1,X,Y,Z)
            "filename": os.path.basename(path),
            "label": self.labels[idx],
        }


class DenseFeatureDataset(Dataset):
    """Precomputed (N, D) feature matrix with per-sample class indices."""

    def __init__(self, feature_matrix: np.ndarray, labels: np.ndarray):
        feature_matrix = np.asarray(feature_matrix, dtype=np.float32)
        labels = np.asarray(labels, dtype=np.int64)
        if feature_matrix.ndim != 2:
            raise ValueError(f"feature_matrix must be 2D (N, D), got {feature_matrix.shape}")
        if feature_matrix.shape[0] != labels.shape[0]:
            raise ValueError(
                f"feature_matrix and labels must have same N, got {feature_matrix.shape[0]} and {labels.shape[0]}"
            )
        self.x = torch.from_numpy(feature_matrix)
        self.y = torch.from_numpy(labels)

    def __len__(self):
        return int(self.x.shape[0])

    def __getitem__(self, idx):
        return {
            "features": self.x[idx],
            "label": self.y[idx],
        }
