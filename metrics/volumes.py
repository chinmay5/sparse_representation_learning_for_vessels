"""
Compact binary-volume representation shared by the generative metrics.

All volumes live in the model XYZ frame used by the sparse cache: real samples
come straight from `NiftiSegOccupancyDatasetSparse.data_cache`, generated NIfTI
files (saved as ZYX) are transposed on load.
"""

import glob
import multiprocessing as mp
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
from skimage.morphology import skeletonize
from tqdm import tqdm


@dataclass
class BinaryVolumeRep:
    """
    Fields:
      - shape: array shape of the full volume
      - fg_idx: sorted 1D flat (C-order) indices of foreground voxels
      - fg_count: number of foreground voxels
      - name: filename or identifier for reporting
      - skeleton_coords: (S, 3) skeleton voxel coordinates, filled by `attach_skeletons`
    """
    shape: Tuple[int, int, int]
    fg_idx: np.ndarray
    fg_count: int
    name: str
    skeleton_coords: Optional[np.ndarray] = None

    def coords(self) -> np.ndarray:
        return np.column_stack(np.unravel_index(self.fg_idx, self.shape))


# =========================
# Loading
# =========================

def sparse_coords_to_flat_indices(coords: np.ndarray, shape: Tuple[int, int, int]) -> np.ndarray:
    coords = np.asarray(coords, dtype=np.int64)
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError(f"Expected sparse coords with shape (K, 3), got {coords.shape}.")
    if coords.shape[0] == 0:
        return np.asarray([], dtype=np.int64)
    if np.any(coords < 0) or np.any(coords >= np.asarray(shape, dtype=np.int64)):
        raise ValueError(f"Sparse coordinates out of bounds for shape {shape}.")
    return np.sort(np.ravel_multi_index(coords.T, dims=shape, order="C").astype(np.int64, copy=False))


def load_real_split(cfg, split: str, max_samples: Optional[int] = None) -> List[BinaryVolumeRep]:
    """Load one split from the cached sparse dataset (model XYZ frame)."""
    from voxel_dataset import NiftiSegOccupancyDatasetSparse

    dataset = NiftiSegOccupancyDatasetSparse(cfg=cfg, split=split, augment=False)
    files = list(dataset.files)
    if max_samples is not None:
        files = files[: int(max_samples)]
    reps = []
    for filename in tqdm(files, desc=f"Loading real {split} split from sparse cache", unit="file"):
        item = dataset.data_cache[filename]
        shape = tuple(int(v) for v in item["resolution"])
        fg_idx = sparse_coords_to_flat_indices(item["sparse_index"], shape)
        reps.append(BinaryVolumeRep(shape=shape, fg_idx=fg_idx, fg_count=int(fg_idx.size), name=os.path.basename(filename)))
    return reps


def load_binary_nifti(path: str, threshold: float = 0.5) -> BinaryVolumeRep:
    """Load a ZYX-saved NIfTI mask and convert it to the model XYZ frame."""
    volume_zyx = np.asanyarray(nib.load(path).dataobj)
    if volume_zyx.ndim != 3:
        raise ValueError(f"Expected 3D NIfTI, got shape {volume_zyx.shape} for {path}")
    bin_arr = volume_zyx.transpose(2, 1, 0) > threshold
    fg_idx = np.flatnonzero(bin_arr.ravel(order="C")).astype(np.int64, copy=False)
    return BinaryVolumeRep(shape=tuple(bin_arr.shape), fg_idx=fg_idx, fg_count=int(fg_idx.size), name=os.path.basename(path))


def load_generated_dataset(folder: str, max_samples: Optional[int] = None, threshold: float = 0.5) -> List[BinaryVolumeRep]:
    paths = sorted(glob.glob(os.path.join(folder, "*.nii.gz")))
    if max_samples is not None:
        paths = paths[: int(max_samples)]
    if not paths:
        raise FileNotFoundError(f"No NIfTI files found in {folder}")
    return [load_binary_nifti(p, threshold=threshold) for p in tqdm(paths, desc=f"Loading dataset from {folder}", unit="file")]


def validate_aligned_grids(named_sets: Sequence[Tuple[str, List[BinaryVolumeRep]]]) -> Tuple[int, int, int]:
    """All volumes of all sets must share one array shape."""
    ref_shape = None
    for name, reps in named_sets:
        if not reps:
            raise ValueError(f"{name} dataset is empty.")
        bad = [rep for rep in reps if rep.shape != reps[0].shape]
        if bad:
            examples = ", ".join(f"{rep.name}:{rep.shape}" for rep in bad[:5])
            raise ValueError(f"{name} contains mixed shapes. Expected {reps[0].shape}. Examples: {examples}")
        if ref_shape is None:
            ref_shape = reps[0].shape
        elif reps[0].shape != ref_shape:
            raise ValueError(f"{name} has shape {reps[0].shape}, expected {ref_shape} like the other sets.")
    return ref_shape


def print_foreground_stats(name: str, reps: List[BinaryVolumeRep]) -> None:
    num_voxels = int(np.prod(reps[0].shape))
    counts = np.asarray([rep.fg_count for rep in reps], dtype=np.float64)
    fractions = counts / float(num_voxels)
    empty = int(np.sum(counts == 0))
    print(
        f"{name} foreground voxels: mean={counts.mean():.1f}, median={np.median(counts):.1f}, "
        f"min={counts.min():.0f}, max={counts.max():.0f}, empty={empty}/{len(reps)}"
    )
    print(
        f"{name} foreground fraction: mean={fractions.mean():.6f}, median={np.median(fractions):.6f}, "
        f"min={fractions.min():.6f}, max={fractions.max():.6f}"
    )


# =========================
# Dense crops and skeletons
# =========================

def dense_cropped_mask(rep: BinaryVolumeRep, padding: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    """Dense mask of the foreground bounding box (+padding) and the crop origin `lo`."""
    coords = rep.coords()
    if len(coords) == 0:
        return np.zeros((1, 1, 1), dtype=bool), np.zeros(3, dtype=np.int64)
    lo = np.maximum(coords.min(0) - padding, 0)
    hi = np.minimum(coords.max(0) + padding + 1, rep.shape)
    mask = np.zeros(tuple(hi - lo), dtype=bool)
    mask[tuple((coords - lo).T)] = True
    return mask, lo


_G_REPS: List[BinaryVolumeRep] = []


def _skeleton_worker(i: int) -> Tuple[int, np.ndarray]:
    mask, lo = dense_cropped_mask(_G_REPS[i])
    return i, (np.argwhere(skeletonize(mask)) + lo).astype(np.int16)


def attach_skeletons(
    reps: List[BinaryVolumeRep],
    cache_path: Optional[str] = None,
    num_workers: Optional[int] = None,
    desc: str = "Skeletonizing",
) -> None:
    """
    Fill `rep.skeleton_coords` (full-grid voxel coordinates) for every rep.

    With `cache_path`, skeletons are reused across runs; an entry is only reused when
    its name and foreground count match the current rep.
    """
    global _G_REPS
    cache = {}
    if cache_path is not None and os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            cache = pickle.load(f)
    todo = []
    for i, rep in enumerate(reps):
        entry = cache.get(rep.name)
        if entry is not None and entry["fg_count"] == rep.fg_count:
            rep.skeleton_coords = entry["skeleton_coords"]
        else:
            todo.append(i)
    print(f"{desc}: {len(reps) - len(todo)} skeletons from cache, computing {len(todo)}")
    if not todo:
        return

    _G_REPS = reps
    workers = num_workers or os.cpu_count()
    # fork shares the reps with the workers instead of pickling every foreground index array.
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as ex:
        for i, coords in tqdm(ex.map(_skeleton_worker, todo), total=len(todo), desc=desc, unit="mask"):
            reps[i].skeleton_coords = coords
    _G_REPS = []

    if cache_path is not None:
        for rep in reps:
            cache[rep.name] = {"fg_count": rep.fg_count, "skeleton_coords": rep.skeleton_coords}
        tmp_path = f"{cache_path}.tmp"
        with open(tmp_path, "wb") as f:
            pickle.dump(cache, f)
        os.replace(tmp_path, cache_path)
