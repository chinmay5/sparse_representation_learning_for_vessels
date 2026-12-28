from __future__ import annotations

import glob
import hashlib
import os
import pickle
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from environment_setup import load_config
from voxel_dataset import compute_skeleton_coords, skeleton_definition


cfg = load_config()

DEFAULT_COSTA_CROP_DIR = cfg.ablation.costa_crop_loc
DEFAULT_RESOLUTION = tuple(int(v) for v in cfg.ablation.costa_crop_resolution)

DEFAULT_SPLIT_DIR = os.path.join(DEFAULT_COSTA_CROP_DIR, "splits")
DEFAULT_CACHE_DIR = os.path.join(DEFAULT_COSTA_CROP_DIR, "numpy_cache")

SKELETON_CACHE_FILE = "skeleton_cache.pkl"
SKELETON_CACHE_VERSION = 1


def save_pickle(data: Any, path: str) -> None:
    with open(path, "wb") as f:
        pickle.dump(data, f)


def load_pickle(path: str) -> Any:
    with open(path, "rb") as f:
        return pickle.load(f)


def make_costa_splits(
    data_dir: str = DEFAULT_COSTA_CROP_DIR,
    split_dir: Optional[str] = None,
    seed: int = 42,
    train_frac: float = 0.7,
    val_frac: float = 0.1,
) -> None:
    if split_dir is None:
        split_dir = os.path.join(data_dir, "splits")
    os.makedirs(split_dir, exist_ok=True)
    split_paths = [os.path.join(split_dir, f"{split}_files.pkl") for split in ("train", "val", "test")]
    if all(os.path.exists(path) for path in split_paths):
        return

    files = sorted(glob.glob(os.path.join(data_dir, "*.nii.gz")))
    if not files:
        raise RuntimeError(f"No .nii.gz files found in {data_dir}")

    rng = random.Random(seed)
    rng.shuffle(files)
    n_total = len(files)
    n_train = int(round(train_frac * n_total))
    n_val = int(round(val_frac * n_total))
    n_train = min(max(n_train, 1), n_total)
    n_val = min(max(n_val, 1), max(n_total - n_train, 0))

    splits = {
        "train": files[:n_train],
        "val": files[n_train:n_train + n_val],
        "test": files[n_train + n_val:],
    }
    for split, split_files in splits.items():
        save_pickle(split_files, os.path.join(split_dir, f"{split}_files.pkl"))
    print(
        f"Created COSTA splits in {split_dir}: "
        f"train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}"
    )


def _cache_path_for_nifti(path: str, cache_dir: str) -> str:
    basename = os.path.basename(path).replace(".nii.gz", "").replace(".nii", "")
    digest = hashlib.sha1(os.path.abspath(path).encode("utf-8")).hexdigest()[:10]
    return os.path.join(cache_dir, f"{basename}_{digest}.npy")


def _load_nifti_dense_xyz(path: str) -> np.ndarray:
    dense_zyx = nib.load(path).get_fdata().astype(np.uint8)
    return dense_zyx.transpose(2, 1, 0)


def load_dense_xyz_cached(path: str, cache_dir: str, expected_shape: Tuple[int, int, int]) -> np.ndarray:
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = _cache_path_for_nifti(path, cache_dir)
    source_mtime = os.path.getmtime(path)

    if os.path.exists(cache_path) and os.path.getmtime(cache_path) >= source_mtime:
        dense = np.load(cache_path, allow_pickle=False)
    else:
        dense = _load_nifti_dense_xyz(path)
        if tuple(dense.shape) != tuple(expected_shape):
            raise ValueError(
                f"Expected cached dense array shape {expected_shape}, got {dense.shape} for {path}"
            )
        np.save(cache_path, dense.astype(np.uint8, copy=False))

    if dense.dtype != np.uint8:
        dense = dense.astype(np.uint8)
    if tuple(dense.shape) != tuple(expected_shape):
        raise ValueError(f"Expected dense array shape {expected_shape}, got {dense.shape} for {path}")
    return dense


def _expected_skeleton_meta() -> Dict[str, Any]:
    return {"version": SKELETON_CACHE_VERSION, "skeleton_definition": skeleton_definition()}


def ensure_costa_skeleton_cache(
    data_dir: str,
    cache_dir: str,
    expected_shape: Tuple[int, int, int],
) -> Dict[str, np.ndarray]:
    """
    Load the skeleton cache {"meta": ..., "data": {crop basename: (S,3) int16 coords of skeletonize(crop)}}
    stored in `data_dir`, computing and saving the skeletons of the crops that are missing.
    Fails if an existing file's meta differs from the expected one (never overwritten).
    """
    cache_path = os.path.join(data_dir, SKELETON_CACHE_FILE)
    expected_meta = _expected_skeleton_meta()
    if os.path.exists(cache_path):
        cached = load_pickle(cache_path)
        if cached["meta"] != expected_meta:
            raise RuntimeError(
                f"Skeleton cache {cache_path} has meta {cached['meta']}, expected {expected_meta}. "
                f"Move or delete it explicitly to rebuild."
            )
    else:
        cached = {"meta": expected_meta, "data": {}}

    files = sorted(glob.glob(os.path.join(data_dir, "*.nii.gz")))
    todo = [f for f in files if os.path.basename(f) not in cached["data"]]
    if todo:
        print(f"Building skeleton coords for {len(todo)}/{len(files)} COSTA crops...")
        for path in tqdm(todo, desc="skeletons"):
            dense = load_dense_xyz_cached(path, cache_dir, expected_shape)
            cached["data"][os.path.basename(path)] = compute_skeleton_coords(dense).astype(np.int16)
        tmp_path = f"{cache_path}.tmp"
        save_pickle(cached, tmp_path)
        os.replace(tmp_path, cache_path)
        print(f"Saved skeleton cache to {cache_path}")
    return cached["data"]


class CostaCropDenseDataset(Dataset):
    def __init__(
        self,
        split: str,
        data_dir: str = DEFAULT_COSTA_CROP_DIR,
        split_dir: Optional[str] = None,
        cache_dir: Optional[str] = None,
        seed: int = 42,
        augment: bool = False,
    ) -> None:
        if split_dir is None:
            split_dir = os.path.join(data_dir, "splits")
        if cache_dir is None:
            cache_dir = os.path.join(data_dir, "numpy_cache")
        make_costa_splits(data_dir=data_dir, split_dir=split_dir, seed=seed)
        self.files: List[str] = load_pickle(os.path.join(split_dir, f"{split}_files.pkl"))
        if not self.files:
            raise RuntimeError(f"COSTA split '{split}' is empty.")
        self.augment = bool(augment)
        self.cache_dir = cache_dir
        self.resolution = DEFAULT_RESOLUTION
        self.skeleton_coords = ensure_costa_skeleton_cache(data_dir, cache_dir, self.resolution)

    def __len__(self) -> int:
        return len(self.files)

    def _augment(self, dense: torch.Tensor) -> torch.Tensor:
        for dim in (1, 2, 3):
            if torch.rand(1).item() > 0.5:
                dense = torch.flip(dense, dims=(dim,))
        if torch.rand(1).item() > 0.5:
            dims = [(1, 2), (1, 3), (2, 3)][torch.randint(0, 3, (1,)).item()]
            dense = torch.rot90(dense, k=torch.randint(0, 4, (1,)).item(), dims=dims)
        return dense

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        filename = self.files[idx]
        # We need to select the right location based on whether we are on the cluster or local.
        filename = os.path.join(DEFAULT_COSTA_CROP_DIR, os.path.basename(filename))
        dense_np = load_dense_xyz_cached(filename, self.cache_dir, self.resolution)
        dense = torch.from_numpy(dense_np).unsqueeze(0).float()
        skeleton_coords = self.skeleton_coords[os.path.basename(filename)].astype(np.int64)
        skeleton = torch.zeros_like(dense)
        skeleton[0, skeleton_coords[:, 0], skeleton_coords[:, 1], skeleton_coords[:, 2]] = 1.0
        # Occupancy and skeleton are stacked as two channels so both get the same flips / rot90.
        occupancy_and_skeleton = torch.cat([dense, skeleton], dim=0)
        if self.augment:
            occupancy_and_skeleton = self._augment(occupancy_and_skeleton)
        return {
            "dense_occupancy": occupancy_and_skeleton[0:1],
            "dense_skeleton": occupancy_and_skeleton[1:2],
            "filename": filename,
        }


class CostaCropSparseDataset(Dataset):
    def __init__(
        self,
        split: str,
        data_dir: str = DEFAULT_COSTA_CROP_DIR,
        split_dir: Optional[str] = None,
        cache_dir: Optional[str] = None,
        seed: int = 42,
        augment: bool = False,
    ) -> None:
        if split_dir is None:
            split_dir = os.path.join(data_dir, "splits")
        if cache_dir is None:
            cache_dir = os.path.join(data_dir, "numpy_cache")
        make_costa_splits(data_dir=data_dir, split_dir=split_dir, seed=seed)
        self.files: List[str] = load_pickle(os.path.join(split_dir, f"{split}_files.pkl"))
        if not self.files:
            raise RuntimeError(f"COSTA split '{split}' is empty.")
        self.augment = bool(augment)
        self.resolution = DEFAULT_RESOLUTION
        self.cache_dir = cache_dir
        self.skeleton_coords = ensure_costa_skeleton_cache(data_dir, cache_dir, self.resolution)

    def __len__(self) -> int:
        return len(self.files)

    def _augment_coords(self, coords: torch.Tensor) -> torch.Tensor:
        coords = coords.clone()
        for axis, size in enumerate(self.resolution):
            if torch.rand(1).item() > 0.5:
                coords[:, axis] = size - 1 - coords[:, axis]
        if torch.rand(1).item() > 0.5:
            axis_a, axis_b = [(0, 1), (0, 2), (1, 2)][torch.randint(0, 3, (1,)).item()]
            k = torch.randint(0, 4, (1,)).item()
            for _ in range(k):
                a = coords[:, axis_a].clone()
                b = coords[:, axis_b].clone()
                coords[:, axis_a] = b
                coords[:, axis_b] = self.resolution[axis_a] - 1 - a
        return coords

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        filename = self.files[idx]
        # We need to select the right location based on whether we are on the cluster or local.
        filename = os.path.join(DEFAULT_COSTA_CROP_DIR, os.path.basename(filename))
        dense = load_dense_xyz_cached(filename, self.cache_dir, self.resolution)
        coords = torch.from_numpy(np.argwhere(dense > 0).astype(np.int32)).int()
        skeleton_coords = torch.from_numpy(self.skeleton_coords[os.path.basename(filename)].astype(np.int32)).int()
        if self.augment and coords.numel() > 0:
            # Occupancy and skeleton coordinates are transformed together so both get the same flips / rot90.
            num_occupied = coords.shape[0]
            merged_coords = self._augment_coords(torch.cat([coords, skeleton_coords], dim=0))
            coords = merged_coords[:num_occupied]
            skeleton_coords = merged_coords[num_occupied:]
        occ = torch.ones((coords.shape[0], 1), dtype=torch.float32)
        return {
            "coords": coords,
            "sparse_occupancy": occ,
            "target_coords": coords,
            "target_sparse_occupancy": occ,
            "skeleton_coords": skeleton_coords,
            "filename": filename,
            "sparsity": float(coords.shape[0]) / float(np.prod(dense.shape)),
        }


def dense_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "dense_occupancy": torch.stack([b["dense_occupancy"] for b in batch], dim=0),
        "dense_skeleton": torch.stack([b["dense_skeleton"] for b in batch], dim=0),
        "filename": [b["filename"] for b in batch],
    }


def sparse_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    sparse_occupancies = []
    sparse_indices = []
    batch_indices = []
    target_sparse_occupancies = []
    target_sparse_indices = []
    target_batch_indices = []
    skeleton_sparse_indices = []
    skeleton_batch_indices = []

    for batch_idx, sample in enumerate(batch):
        sparse_occupancy = sample["sparse_occupancy"]
        sparse_index = sample["coords"]
        target_sparse_occupancy = sample["target_sparse_occupancy"]
        target_sparse_index = sample["target_coords"]
        sparse_occupancies.append(sparse_occupancy)
        sparse_indices.append(sparse_index)
        batch_indices.append(torch.full((len(sparse_occupancy),), batch_idx, dtype=torch.long))
        target_sparse_occupancies.append(target_sparse_occupancy)
        target_sparse_indices.append(target_sparse_index)
        target_batch_indices.append(torch.full((len(target_sparse_occupancy),), batch_idx, dtype=torch.long))
        skeleton_sparse_indices.append(sample["skeleton_coords"])
        skeleton_batch_indices.append(torch.full((len(sample["skeleton_coords"]),), batch_idx, dtype=torch.long))

    return {
        "sparse_occupancy": torch.cat(sparse_occupancies, dim=0),
        "sparse_index": torch.cat(sparse_indices, dim=0),
        "batch_idx": torch.cat(batch_indices, dim=0),
        "target_sparse_occupancy": torch.cat(target_sparse_occupancies, dim=0),
        "target_sparse_index": torch.cat(target_sparse_indices, dim=0),
        "target_batch_idx": torch.cat(target_batch_indices, dim=0),
        "skeleton_sparse_index": torch.cat(skeleton_sparse_indices, dim=0),
        "skeleton_batch_idx": torch.cat(skeleton_batch_indices, dim=0),
        "filename": [b["filename"] for b in batch],
    }


if __name__ == "__main__":
    make_costa_splits()
    for split_name in ("train", "val", "test"):
        ds = CostaCropDenseDataset(split=split_name)
        print(split_name, len(ds), Path(ds.files[0]).name)
