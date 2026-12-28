from __future__ import annotations

import os
from typing import Dict, Optional, Tuple

import nibabel as nib
import numpy as np
import torch

from .dataset import DenseVoxelDataset


class NpyCacheDenseVoxelDataset(DenseVoxelDataset):
    """
    DenseVoxelDataset that reads each volume from a per-volume .npy cache instead of the NIfTI file.

    The cache holds one C-contiguous uint8 .npy per volume, in the model XYZ frame (the array the parent dataset
    builds from the NIfTI file). A missing .npy is written from the NIfTI file on first access and the in-memory
    array is used for that sample; an existing one is loaded in full.

    Everything after loading is the parent's pipeline in the parent's order: skeleton mask, flips / rot90 of the
    full volume, then the random crop. For the same torch RNG state the samples equal those of DenseVoxelDataset.
    """

    def __init__(
        self,
        npy_cache_dir: str,
        split: str,
        cfg,
        crop_size: int | Tuple[int, int, int] | None = None,
        min_fg_fraction: float = 0.0,
        max_crop_tries: int = 20,
        augment: bool = False,
        skeleton_coords: Optional[Dict[str, np.ndarray]] = None,
    ) -> None:
        super().__init__(
            split=split,
            cfg=cfg,
            crop_size=crop_size,
            min_fg_fraction=min_fg_fraction,
            max_crop_tries=max_crop_tries,
            augment=augment,
            skeleton_coords=skeleton_coords,
        )
        self.npy_cache_dir = npy_cache_dir

    def _npy_path(self, filename: str) -> str:
        name = os.path.basename(filename)
        if not name.endswith(".nii.gz"):
            raise ValueError(f"Expected a .nii.gz file name, got {filename}")
        return os.path.join(self.npy_cache_dir, name[:-len(".nii.gz")] + ".npy")

    def _load_volume_from_nifti(self, filename: str) -> np.ndarray:
        """(X, Y, Z) C-contiguous uint8 occupancy, same values as the parent dataset's volume."""
        nii_path = os.path.join(self.cfg.data.processed_dir_isotropic_cropped, os.path.basename(filename))
        volume = np.asarray(nib.load(nii_path).dataobj).astype(np.uint8, copy=False)
        return np.ascontiguousarray(volume.transpose(2, 1, 0))

    def _write_npy_atomically(self, volume: np.ndarray, npy_path: str) -> None:
        os.makedirs(self.npy_cache_dir, exist_ok=True)
        tmp_path = f"{npy_path}.{os.getpid()}.tmp"
        with open(tmp_path, "wb") as f:
            np.save(f, volume)
        os.replace(tmp_path, npy_path)

    def _load_volume(self, filename: str) -> np.ndarray:
        """Cached volume; on a cache miss the .npy is written and the in-memory volume returned."""
        npy_path = self._npy_path(filename)
        if os.path.exists(npy_path):
            return np.load(npy_path)
        volume = self._load_volume_from_nifti(filename)
        self._write_npy_atomically(volume, npy_path)
        return volume

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        filename = self.files[i]
        dense = torch.from_numpy(self._load_volume(filename)).unsqueeze(0)
        if self.skeleton_coords is not None:
            # channel 0: occupancy, channel 1: skeleton; both get the same augmentation and crop
            dense = torch.cat([dense, self._skeleton_mask(filename, dense)], dim=0)
        if self.augment:
            dense = self._random_flip_dense(dense)
            if torch.rand(1).item() > 0.5:
                dense = self._random_rotate_90_dense(dense)
        dense = self._random_crop(dense)
        dense = dense.to(torch.float32)
        if self.skeleton_coords is None:
            return {
                "dense_occupancy": dense,
                "filename": filename,
            }
        return {
            "dense_occupancy": dense[:1],
            "skeleton": dense[1:],
            "filename": filename,
        }
