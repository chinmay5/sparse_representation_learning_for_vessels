from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from typing import Any, Dict, Tuple, List, Optional

import numpy as np
from omegaconf import OmegaConf
import torch
from torch.utils.data import Dataset
import tqdm
import pickle
import nibabel as nib
from scipy.ndimage import binary_dilation, generate_binary_structure
from skimage.morphology import skeletonize

import random



def load_pickle(filename:str):
    with open(filename, 'rb') as f:
        data = pickle.load(f)
    return data

def save_pickle(data, filename:str):
    with open(filename, 'wb') as f:
        pickle.dump(data, f)


SPARSE_CACHE_VERSION = 3
SPARSE_CACHE_SPLITS = ("train", "val", "test")
SPARSE_CACHE_NUM_WORKERS = min(8, os.cpu_count() or 1)
# Background margin kept around the foreground bbox when skeletonizing. Verified on real
# volumes to give exactly the same tubed skeleton as the full-volume computation.
SKELETON_BBOX_PAD = 2
SKELETON_CACHE_VERSION = 1
SKELETON_CACHE_SPLITS = ("train", "val")  # val needs the skeleton for the logged skeleton term
SKELETON_CACHE_NUM_WORKERS = min(8, os.cpu_count() or 1)
INT16_MAX = np.iinfo(np.int16).max


def _tubed_skeleton_index(fg: np.ndarray, fg_index: np.ndarray) -> np.ndarray:
    """
    Tubed GT skeleton: skeletonize(fg), dilated once with the 6-connected (radius-1
    diamond) structure, then intersected with fg so it stays a subset of the GT voxels.

    Computed on the foreground bbox (from `fg_index`, the (K,3) coords of `fg`) padded
    by SKELETON_BBOX_PAD voxels, then shifted back to the frame of `fg`.
    Returns (S,3) int32 coords.
    """
    lo = np.maximum(fg_index.min(axis=0) - SKELETON_BBOX_PAD, 0)
    hi = np.minimum(fg_index.max(axis=0) + 1 + SKELETON_BBOX_PAD, fg.shape)
    fg_crop = fg[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    skeleton = skeletonize(fg_crop)
    tube = binary_dilation(skeleton, structure=generate_binary_structure(3, 1))
    return (np.argwhere(tube & fg_crop) + lo).astype(np.int32)


def _build_sparse_cache_item(
    filename: str,
    processed_dir: str,
) -> Tuple[str, Dict[str, np.ndarray]]:
    """
    Build one cache item (all coords are XYZ in the transposed model frame):
      sparse_index: (K,3) int32 GT foreground voxels
      skeleton_sparse_index: (S,3) int32 tubed GT skeleton, subset of sparse_index
      sparsity: float foreground fraction
      resolution: (3,) grid shape
    """
    nift_volume = nib.load(os.path.join(processed_dir, os.path.basename(filename)))
    gt = nift_volume.get_fdata().astype(np.uint8)  # native NIfTI shape matches cfg.data.base_resolution
    gt = gt.transpose(2, 1, 0)  # Previous working semantics: convert native array to model XYZ frame.
    # gt = gt  # Native-array semantics; keep disabled for compatibility with the good VAE run.

    fg = gt > 0
    sparse_index = np.argwhere(fg).astype(np.int32)
    skeleton_sparse_index = _tubed_skeleton_index(fg, sparse_index)
    fg_fraction = float(sparse_index.shape[0]) / float(gt.size)
    cur_resolution = tuple(int(v) for v in gt.shape)

    return filename, {
        "sparsity": fg_fraction,
        "sparse_index": sparse_index,
        "skeleton_sparse_index": skeleton_sparse_index,
        "resolution": cur_resolution,
    }


def _build_sparse_cache_split_parallel(
    files: List[str],
    processed_dir: str,
    desc: str,
) -> Dict[str, Dict[str, np.ndarray]]:
    num_workers = SPARSE_CACHE_NUM_WORKERS
    build_item = partial(
        _build_sparse_cache_item,
        processed_dir=processed_dir,
    )
    if num_workers == 1:
        items = [
            build_item(filename)
            for filename in tqdm.tqdm(files, desc=f"{desc} (1 worker)")
        ]
    else:
        print(f"{desc}: using {num_workers} worker processes.")
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            items = list(tqdm.tqdm(
                executor.map(build_item, files),
                total=len(files),
                desc=desc,
            ))
    return {fname: item for fname, item in items}


def load_gt_occupancy(filename: str, processed_dir: str) -> np.ndarray:
    """
    Load a sample's GT segmentation and put it in the model's XYZ frame.

    Mirrors `_build_sparse_cache_item` exactly (same `.transpose(2, 1, 0)`), so coordinates computed
    here match the cached `sparse_index` at train time.
    """
    nift_volume = nib.load(os.path.join(processed_dir, os.path.basename(filename)))
    gt = nift_volume.get_fdata().astype(np.uint8)
    gt = gt.transpose(2, 1, 0)  # native (Z,Y,X) -> model (X,Y,Z)
    return gt > 0


def skeleton_definition() -> Dict:
    """Cache-key description of the skeleton."""
    return {
        "method": "skimage.morphology.skeletonize",
        "dilation": None,
        "bbox_pad": SKELETON_BBOX_PAD,
    }


def compute_skeleton_coords(gt: np.ndarray) -> np.ndarray:
    """
    (S,3) int coords of skeletonize(gt), in the frame of `gt`.

    Skeletonizes only the foreground bbox padded by SKELETON_BBOX_PAD voxels, then shifts back.
    """
    gt = gt > 0
    fg_index = np.argwhere(gt)
    if fg_index.shape[0] == 0:
        raise ValueError("Empty GT volume: no skeleton to compute.")
    lo = np.maximum(fg_index.min(axis=0) - SKELETON_BBOX_PAD, 0)
    hi = np.minimum(fg_index.max(axis=0) + 1 + SKELETON_BBOX_PAD, gt.shape)
    crop = gt[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    return np.argwhere(skeletonize(crop)) + lo


def _build_skeleton_item(filename: str, processed_dir: str) -> Tuple[str, np.ndarray]:
    gt = load_gt_occupancy(filename, processed_dir)
    if max(gt.shape) > INT16_MAX:
        raise ValueError(f"{filename}: shape {gt.shape} does not fit int16 skeleton coords.")
    return filename, compute_skeleton_coords(gt).astype(np.int16)


def _skeleton_cache_path(cfg) -> str:
    return os.path.join(cfg.data.processed_dir_isotropic_cropped_cache, cfg.training.cache_file)


def _expected_skeleton_meta(cfg) -> Dict:
    return {
        "version": SKELETON_CACHE_VERSION,
        "skeleton_definition": skeleton_definition(),
        "processed_dir": str(cfg.data.processed_dir_isotropic_cropped),
    }


def ensure_skeleton_cache(cfg, splits=SKELETON_CACHE_SPLITS) -> Dict[str, Dict[str, np.ndarray]]:
    """
    Load the skeleton cache {"meta": ..., "data": {split: {filename: (S,3) int16}}},
    computing and saving any split that is missing. Returns the cached data.
    Fails if an existing file's meta differs from the expected one (never overwritten).
    """
    cache_path = _skeleton_cache_path(cfg)
    expected_meta = _expected_skeleton_meta(cfg)
    if os.path.exists(cache_path):
        cached = load_pickle(cache_path)
        if cached["meta"] != expected_meta:
            raise RuntimeError(
                f"Skeleton cache {cache_path} has meta {cached['meta']}, expected {expected_meta}. "
                f"Move or delete it explicitly to rebuild."
            )
    else:
        os.makedirs(cfg.data.processed_dir_isotropic_cropped_cache, exist_ok=True)
        cached = {"meta": expected_meta, "data": {}}

    updated = False
    for split in splits:
        files = [str(f) for f in load_pickle(
            os.path.join(cfg.data.processed_dir_isotropic_splits, f"{split}_files.pkl"))]
        split_data = cached["data"].get(split, {})
        todo = [f for f in files if f not in split_data]
        if not todo:
            continue
        print(f"[{split}] building skeleton coords for {len(todo)}/{len(files)} volumes ({SKELETON_CACHE_NUM_WORKERS} workers)...")
        start = time.time()
        build_item = partial(_build_skeleton_item, processed_dir=cfg.data.processed_dir_isotropic_cropped)
        with ProcessPoolExecutor(max_workers=SKELETON_CACHE_NUM_WORKERS) as executor:
            for filename, coords in tqdm.tqdm(executor.map(build_item, todo), total=len(todo), desc=split):
                split_data[filename] = coords
        cached["data"][split] = split_data
        updated = True
        print(f"[{split}] skeleton build took {time.time() - start:.0f}s")

    if updated:
        tmp_path = f"{cache_path}.tmp"
        save_pickle(cached, tmp_path)
        os.replace(tmp_path, cache_path)
        print(f"Saved skeleton cache to {cache_path}")
    return cached["data"]


def enumerate_deterministic_augmentations(
    resolution: Tuple[int, int, int]
) -> List[Dict[str, Optional[int]]]:
    """Enumerate all deterministic flip + 90-degree rotation combos valid for a resolution."""
    res_x, res_y, res_z = resolution
    valid_axes: List[str] = []
    if res_x == res_y:
        valid_axes.append("z")
    if res_x == res_z:
        valid_axes.append("y")
    if res_y == res_z:
        valid_axes.append("x")

    rotations: List[Dict[str, Optional[int]]] = [{"axis": None, "k": 0}]
    for axis in valid_axes:
        for k in (1, 2, 3):
            rotations.append({"axis": axis, "k": k})

    flips: List[Tuple[bool, bool, bool]] = []
    for fx in (False, True):
        for fy in (False, True):
            for fz in (False, True):
                flips.append((fx, fy, fz))

    aug_params: List[Dict[str, Optional[int]]] = []
    for flip in flips:
        for rot in rotations:
            aug_params.append({
                "flip": flip,
                "axis": rot["axis"],
                "k": rot["k"],
            })
    return aug_params


def apply_deterministic_flip(
    coords: torch.Tensor,
    resolution: Tuple[int, int, int],
    flip: Tuple[bool, bool, bool]
) -> torch.Tensor:
    """Apply a deterministic per-axis flip."""
    coords = coords.clone()
    for axis, do_flip in enumerate(flip):
        if do_flip:
            coords[:, axis] = resolution[axis] - 1 - coords[:, axis]
    return coords


def apply_deterministic_rotation(
    coords: torch.Tensor,
    resolution: Tuple[int, int, int],
    axis: Optional[str],
    k: int
) -> torch.Tensor:
    """Apply a deterministic 90° rotation around a valid axis."""
    if axis is None or k == 0:
        return coords

    res_x, res_y, res_z = resolution
    coords = coords.clone()

    def _rot90(a, b, n, k_rot):
        if k_rot == 1:
            return b, n - 1 - a
        if k_rot == 2:
            return n - 1 - a, n - 1 - b
        return n - 1 - b, a

    # NOTE: coords[:, i] is a view, not a copy. _rot90's k==3 branch returns `a`
    # unchanged (aliased to the first input), so without cloning here, assigning
    # coords[:, idx1] first (below) silently corrupts the value coords[:, idx2]
    # then reads, collapsing the rotation into a non-bijective mapping and
    # producing duplicate coordinates.
    if axis == "z":
        n = res_x
        x, y = coords[:, 0].clone(), coords[:, 1].clone()
        x2, y2 = _rot90(x, y, n, k)
        coords[:, 0], coords[:, 1] = x2, y2
    elif axis == "y":
        n = res_x
        x, z = coords[:, 0].clone(), coords[:, 2].clone()
        x2, z2 = _rot90(x, z, n, k)
        coords[:, 0], coords[:, 2] = x2, z2
    else:  # axis == "x"
        n = res_y
        y, z = coords[:, 1].clone(), coords[:, 2].clone()
        y2, z2 = _rot90(y, z, n, k)
        coords[:, 1], coords[:, 2] = y2, z2

    return coords.long()


class NiftiSegOccupancyDatasetSparse(Dataset):
    """
    Native-shape sparse dataset from cache with optional data augmentation.

    Returns:
      coords: (K,3) int XYZ coordinates of foreground voxels
      sparse_occupancy: (K,1) float occupancy values (ones)
      target_coords: (K,3) int XYZ reconstruction targets (identical to coords)
      skeleton_coords: (S,3) int XYZ tubed GT skeleton voxels (subset of coords)
      filename: str sample identifier
      sparsity: float foreground fraction (for analysis)
    """

    def __init__(
        self,
        cfg: OmegaConf,
        split: str = "train",
        augment: bool = False,
    ):
        self.cfg = cfg
        self.files = load_pickle(os.path.join(cfg.data.processed_dir_isotropic_splits, f"{split}_files.pkl"))
        if len(self.files) == 0:
            raise RuntimeError(f"Split '{split}' is empty.")
        self.split = split
        self.base_resolution = [int(v) for v in list(self.cfg.data.base_resolution)]

        self.augment = augment
        print(f"Using augmentations: {self.augment}")
        self.data_cache = self._preload_all_cache_metadata()


    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        filename = self.files[i]
        c = self.data_cache[filename]
        self._current_resolution = c["resolution"]

        occ_index = torch.from_numpy(c["sparse_index"]).long()                 # (K,3) XYZ
        skeleton_index = torch.from_numpy(c["skeleton_sparse_index"]).long()  # (S,3) XYZ
        occ = torch.ones((occ_index.shape[0], 1), dtype=torch.float32)

        # Apply augmentations
        if self.augment:
            # Transform occupancy and skeleton coords together so both get the same flip / rotation.
            n_occ = occ_index.shape[0]
            merged_coords = torch.cat([occ_index, skeleton_index], dim=0)
            merged_features = torch.ones((merged_coords.shape[0], 1), dtype=torch.float32)

            merged_coords, merged_features = self._random_flip(
                coords=merged_coords, features=merged_features
            )
            if torch.rand(1).item() > 0.5:
                merged_coords, merged_features = self._random_rotate_90_any_axis(
                    coords=merged_coords, features=merged_features
                )
            occ_index = merged_coords[:n_occ]
            skeleton_index = merged_coords[n_occ:]
            occ = merged_features[:n_occ]

        return {
            "coords": occ_index.int(),      # input coords used by encoder
            "sparse_occupancy": occ.float(),
            "target_coords": occ_index.int(),  # target coords used for reconstruction supervision (same as input)
            "skeleton_coords": skeleton_index.int(),  # tubed GT skeleton for the skeleton recall loss
            "filename": filename,
            "sparsity": c["sparsity"]
        }

    def _load_split_files_for_cache(self) -> Dict[str, List[str]]:
        split_files = {}
        for split in SPARSE_CACHE_SPLITS:
            split_path = os.path.join(
                self.cfg.data.processed_dir_isotropic_splits,
                f"{split}_files.pkl",
            )
            files = load_pickle(split_path)
            if len(files) == 0:
                raise RuntimeError(f"Split '{split}' is empty.")
            split_files[split] = [str(f) for f in files]
        return split_files

    def _preload_all_cache_metadata(self) -> Dict[str, Dict[str, np.ndarray]]:
        """Load (or build) the cache {"meta": ..., "data": {split: {filename: item}}} and return this split."""
        cache_name = "occupancy_sparse_cache_v3.pkl"
        cache_path = os.path.join(self.cfg.data.processed_dir_isotropic_cropped_cache, cache_name)
        os.makedirs(self.cfg.data.processed_dir_isotropic_cropped_cache, exist_ok=True)
        split_files = self._load_split_files_for_cache()
        expected_meta = {
            "version": SPARSE_CACHE_VERSION,
            "processed_dir": str(self.cfg.data.processed_dir_isotropic_cropped),
            "split_files": split_files,
        }

        if os.path.exists(cache_path):
            cached = load_pickle(cache_path)
            if cached.get("meta", {}) == expected_meta:
                print(f"Loaded preprocessed sparse cache from: {cache_path}")
                return cached["data"][self.split]
            print(f"Found stale sparse cache at {cache_path}; rebuilding...")

        print("Preprocessing sparse dataset cache...")
        data_cache = {}
        for split in SPARSE_CACHE_SPLITS:
            data_cache[split] = _build_sparse_cache_split_parallel(
                files=split_files[split],
                processed_dir=self.cfg.data.processed_dir_isotropic_cropped,
                desc=f"Building {split} sparse cache",
            )

        tmp_cache_path = f"{cache_path}.tmp"
        save_pickle({"meta": expected_meta, "data": data_cache}, tmp_cache_path)
        os.replace(tmp_cache_path, cache_path)
        print(f"Saved preprocessed sparse cache to: {cache_path}")
        return data_cache[self.split]

    def _random_flip(
        self,
        coords: torch.Tensor,
        features: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Random flip with per-axis resolution"""
        resolution = self._current_resolution
        coords = coords.clone()
        for axis in [0, 1, 2]:
            if torch.rand(1).item() > 0.5:
                coords[:, axis] = resolution[axis] - 1 - coords[:, axis]
        return coords, features

    def _random_rotate_90_any_axis(
        self,
        coords: torch.Tensor,
        features: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Random 90-degree rotation around a valid axis.
        Only rotates in planes where the corresponding resolutions match.
        """
        resolution = self._current_resolution
        res_x, res_y, res_z = resolution
        valid_axes = []
        if res_x == res_y:
            valid_axes.append("z")  # rotate in XY plane
        if res_x == res_z:
            valid_axes.append("y")  # rotate in XZ plane
        if res_y == res_z:
            valid_axes.append("x")  # rotate in YZ plane
        
        if not valid_axes:
            return coords, features
        
        axis = random.choice(valid_axes)
        k = torch.randint(0, 4, (1,)).item()
        if k == 0:
            return coords, features
        
        coords = coords.clone()

        def _rot90(a, b, n, k_rot):
            if k_rot == 1:
                return b, n - 1 - a
            if k_rot == 2:
                return n - 1 - a, n - 1 - b
            # k_rot == 3
            return n - 1 - b, a

        # NOTE: coords[:, i] is a view, not a copy. _rot90's k==3 branch returns `a`
        # unchanged (aliased to the first input), so without cloning here, assigning
        # coords[:, idx1] first (below) silently corrupts the value coords[:, idx2]
        # then reads, collapsing the rotation into a non-bijective mapping and
        # producing duplicate coordinates.
        if axis == "z":
            n = res_x
            x, y = coords[:, 0].clone(), coords[:, 1].clone()
            x2, y2 = _rot90(x, y, n, k)
            coords[:, 0], coords[:, 1] = x2, y2
        elif axis == "y":
            n = res_x
            x, z = coords[:, 0].clone(), coords[:, 2].clone()
            x2, z2 = _rot90(x, z, n, k)
            coords[:, 0], coords[:, 2] = x2, z2
        else:  # axis == "x"
            n = res_y
            y, z = coords[:, 1].clone(), coords[:, 2].clone()
            y2, z2 = _rot90(y, z, n, k)
            coords[:, 1], coords[:, 2] = y2, z2
        
        return coords.long(), features
    


class SkeletonOccupancyDatasetSparse(NiftiSegOccupancyDatasetSparse):
    """
    NiftiSegOccupancyDatasetSparse whose samples carry the GT skeleton coordinates (`skeleton_coords`,
    (S,3) int XYZ) given per filename. The skeleton is merged into the occupancy coords before the random
    flips / rot90, so it follows the same augmentation. The input and the reconstruction target are the
    same voxel set.
    """

    def __init__(
        self,
        cfg: OmegaConf,
        split: str,
        augment: bool,
        skeleton_coords: Dict[str, np.ndarray],
        max_files: Optional[int] = None,
    ):
        super().__init__(cfg=cfg, split=split, augment=augment)
        self.skeleton_coords = skeleton_coords
        if max_files is not None:
            self.files = self.files[:max_files]

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        # Same as NiftiSegOccupancyDatasetSparse.__getitem__ except the skeleton source: the bare skeleton from
        # `skeleton_coords` instead of the cache's tubed `skeleton_sparse_index`. Keep the augmentation in sync.
        filename = self.files[i]
        c = self.data_cache[filename]
        self._current_resolution = c["resolution"]

        occ_index = torch.from_numpy(c["sparse_index"]).long()
        skeleton_index = torch.from_numpy(self.skeleton_coords[filename]).long()
        occ = torch.ones((occ_index.shape[0], 1), dtype=torch.float32)

        if self.augment:
            n_occ = occ_index.shape[0]
            merged_coords = torch.cat([occ_index, skeleton_index], dim=0)
            merged_features = torch.ones((merged_coords.shape[0], 1), dtype=torch.float32)

            merged_coords, merged_features = self._random_flip(
                coords=merged_coords, features=merged_features
            )
            if torch.rand(1).item() > 0.5:
                merged_coords, merged_features = self._random_rotate_90_any_axis(
                    coords=merged_coords, features=merged_features
                )

            occ_index = merged_coords[:n_occ]
            skeleton_index = merged_coords[n_occ:]

        return {
            "coords": occ_index.int(),
            "sparse_occupancy": occ,
            "target_coords": occ_index.int(),
            "skeleton_coords": skeleton_index.int(),
            "filename": filename,
            "sparsity": c["sparsity"],
        }


# The ATM dataset which is a subset of the whole volume.
# We shall use this dataset for the infill task.

class NiftiSegATMSpaseDataset(NiftiSegOccupancyDatasetSparse):
    """
    The ATM subset of NiftiSegOccupancyDatasetSparse.
    """

    def __init__(
        self,
        cfg: OmegaConf,
        split: str = "train",
        normalize: bool = True,
        augment: bool = False,
    ):
        self.cfg = cfg
        files = load_pickle(os.path.join(cfg.data.processed_dir_isotropic_splits, f"{split}_files.pkl"))
        # Let us filter filenames to retain only the ATM subset files.
        self.files = [x for x in files if "atm" in os.path.basename(x).lower()] # Doing a lower just to be safe. We can also do a more strict check if needed.

        if len(self.files) == 0:
            raise RuntimeError(f"Split '{split}' is empty.")
        self.split = split
        self._current_resolution = [int(v) for v in list(self.cfg.data.base_resolution)]

        self.normalize = normalize
        self.augment = augment
        self.data_cache = self._preload_all_cache_metadata()
        print(f"Using augmentations: {self.augment}")


class ATMInfillDataset(Dataset):
    """
    The ATM subset of NiftiSegOccupancyDatasetSparse.
    """

    def __init__(
        self,
        cfg: OmegaConf,
        split: str,
        normalize: bool = True,
    ):
        assert split in ["val", "test"], "Split must be 'val' or 'test'"
        self.cfg = cfg
        files = load_pickle(os.path.join(cfg.data.processed_dir_isotropic_splits, f"{split}_files.pkl"))
        
        # Let us filter filenames to retain only the ATM subset files.
        self.files = [x for x in files if "atm" in os.path.basename(x).lower()] # Doing a lower just to be safe. We can also do a more strict check if needed.

        if len(self.files) == 0:
            raise RuntimeError(f"Split '{split}' is empty.")
        self.split = split
        self.base_resolution = [int(v) for v in list(self.cfg.data.base_resolution)]

        self.normalize = normalize

    def __len__(self) -> int:
        return len(self.files)
    
    def __getitem__(self, idx:int):
        filename = self.files[idx]
        # Load the file from the atm_infill location
        nifti_path = os.path.join(self.cfg.data.atm_infill_dataset_dir, os.path.basename(filename))
        np_data = nib.load(nifti_path).get_fdata().astype(np.uint8)  # (Z,Y,X)
        np_data = np_data.transpose(2, 1, 0)  # (X,Y,Z)
        coords = np.argwhere(np_data > 0)  # (K,3) XYZ
        return {
            "coords": torch.as_tensor(coords).int(),      # (K,3) XYZ
            "filename": filename,
        }



def sparse_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
    """
    Collate function for batching sparse voxel data. 
    
    This is the KEY function that creates 'batch_idx' needed for training! 
    
    Args:
        batch: List of samples from __getitem__
        
    Returns:
        dict with keys:
            - 'sparse_occupancy':  Concatenated occupancy values, shape (total_points,)
            - 'sparse_index': Concatenated 3D coordinates, shape (total_points, 3)
            - 'batch_idx': Batch index for each point, shape (total_points,)
            - 'target_sparse_index': Concatenated target coordinates ('target_coords', falling back to
              'coords'), shape (total_target_points, 3)
            - 'target_batch_idx': Batch index for each target point, shape (total_target_points,)
            - 'sample_ids': List of sample identifiers
            - 'skeleton_sparse_index': Concatenated skeleton coordinates (tubed skeleton, or the bare skeleton of
              SkeletonOccupancyDatasetSparse), shape (total_skeleton_points, 3)
            - 'skeleton_batch_idx': Batch index for each skeleton point, shape (total_skeleton_points,)
              (both skeleton keys only when the samples contain 'skeleton_coords')
        A sample's 'target_sparse_occupancy' (if any) is ignored: target occupancy is all ones.
    """
    sparse_occupancies = []
    sparse_indices = []
    batch_indices = []
    target_sparse_indices = []
    target_batch_indices = []
    has_skeleton = "skeleton_coords" in batch[0]
    skeleton_sparse_indices = []
    skeleton_batch_indices = []
    
    for batch_idx, sample in enumerate(batch):
        sparse_occupancy = sample['sparse_occupancy']
        sparse_index = sample['coords']
        target_sparse_index = sample.get('target_coords', sparse_index)
        
        # Create batch index tensor (same value for all points in this sample)
        batch_idx_tensor = torch.full((len(sparse_occupancy),), batch_idx, dtype=torch.long)
        target_batch_idx_tensor = torch.full((len(target_sparse_index),), batch_idx, dtype=torch.long)
        
        sparse_occupancies.append(sparse_occupancy)
        sparse_indices.append(sparse_index)
        batch_indices.append(batch_idx_tensor)
        target_sparse_indices.append(target_sparse_index)
        target_batch_indices.append(target_batch_idx_tensor)
        if has_skeleton:
            skeleton_sparse_index = sample['skeleton_coords']
            skeleton_sparse_indices.append(skeleton_sparse_index)
            skeleton_batch_indices.append(
                torch.full((len(skeleton_sparse_index),), batch_idx, dtype=torch.long)
            )
    
    # Concatenate all samples in the batch
    batched_data = {
        'sparse_occupancy':  torch.cat(sparse_occupancies, dim=0),           # Shape: (total_points,)
        'sparse_index': torch.cat(sparse_indices, dim=0),      # Shape: (total_points, 3)
        'batch_idx': torch.cat(batch_indices, dim=0),          # Shape: (total_points,) - THIS IS THE KEY! 
        'target_sparse_index': torch.cat(target_sparse_indices, dim=0),
        'target_batch_idx': torch.cat(target_batch_indices, dim=0),
        "filename": [b["filename"] for b in batch],
    }
    if has_skeleton:
        batched_data['skeleton_sparse_index'] = torch.cat(skeleton_sparse_indices, dim=0)
        batched_data['skeleton_batch_idx'] = torch.cat(skeleton_batch_indices, dim=0)
    
    return batched_data


if __name__ == "__main__":
    # simple test
    from environment_setup import load_config
    cfg = load_config()
    dataset = NiftiSegOccupancyDatasetSparse(cfg=cfg,
                                        split="train")
    print(f"Train Dataset length: {len(dataset)}")
    dataset = NiftiSegOccupancyDatasetSparse(cfg=cfg,
                                        split="val")
    print(f"Validation Dataset length: {len(dataset)}")
    dataset = NiftiSegOccupancyDatasetSparse(cfg=cfg,
                                        split="test")
    print(f"Test Dataset length: {len(dataset)}")
    # Let us plot the sparsity distribution
    sparsity_list = []
    for idx in range(len(dataset)):
        sample = dataset[idx]
        sparsity_list.append(sample["sparsity"])
    sparsity_array = np.array(sparsity_list)
    print(f"Sparsity statistics over {len(dataset)} samples:")
    # Let us plot the distribution
    import matplotlib.pyplot as plt
    plt.hist(sparsity_array, bins=50)
    plt.title("Sparsity Distribution")
    plt.xlabel("Foreground Fraction")
    plt.ylabel("Number of Samples")
    plt.savefig("sparsity_distribution.png")
    print(f"  Min sparsity: {sparsity_array.min():.5f}")
    print(f"  Max sparsity: {sparsity_array.max():.5f}")
    print(f"  Mean sparsity: {sparsity_array.mean():.5f}")
    print(f"  Median sparsity: {np.median(sparsity_array):.5f}")
        # print("Sample keys and shapes:")
        # for k, v in sample.items():
        #     if isinstance(v, torch.Tensor):
        #         print(f"  {k}: {v.shape}")
        #     else:
        #         print(f"  {k}: {v}")
