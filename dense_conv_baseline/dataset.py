from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import nibabel as nib
import numpy as np
import os
import pickle

from torch.utils.data import Dataset

def load_pickle(path: str):
    with open(path, 'rb') as f:
        return pickle.load(f)


class DenseVoxelDataset(Dataset):
    """
    Dense voxel dataset.

    If `skeleton_coords` ({str(filename): (S, 3) int coords of the GT skeleton in the model XYZ frame}) is given,
    the skeleton is rasterised to a mask and goes through the same flips, rot90 and crop as the occupancy.

    Output keys:
      - dense_occupancy: (1, X, Y, Z) float32
      - skeleton: (1, X, Y, Z) float32 in {0, 1}; only present when `skeleton_coords` is given
      - filename: str
    """

    def __init__(
        self,
        split: str,
        cfg,
        crop_size: int | Tuple[int, int, int] | None = None,
        min_fg_fraction: float = 0.0,
        max_crop_tries: int = 20,
        augment: bool = False,
        skeleton_coords: Optional[Dict[str, np.ndarray]] = None,
        *args, **kwargs
    ) -> None:
        super(DenseVoxelDataset, self).__init__()
        self.cfg = cfg
        self.skeleton_coords = skeleton_coords
        self.augment = augment
        self.base_resolution = [int(v) for v in self.cfg.data.base_resolution]
        self._fixed_resolution = tuple(int(v) for v in self.base_resolution)
        if crop_size is None:
            self.crop_size = None
        elif isinstance(crop_size, int):
            self.crop_size = (crop_size, crop_size, crop_size)
        else:
            self.crop_size = tuple(int(v) for v in crop_size)
        self.min_fg_fraction = float(min_fg_fraction)
        self.max_crop_tries = int(max_crop_tries)
        self.files = load_pickle(os.path.join(cfg.data.processed_dir_isotropic_splits, f"{split}_files.pkl"))
        # Quick check
        # self.files = self.files[0:2]
        if len(self.files) == 0:
            raise RuntimeError(f"Split '{split}' is empty.")

    def _infer_resolution(self, sparse_index: torch.Tensor) -> Tuple[int, int, int]:
        return self._fixed_resolution
    
    def __len__(self) -> int:
        return len(self.files)


    def _random_crop(self, dense: torch.Tensor) -> torch.Tensor:
        # dense shape: (C, X, Y, Z); channel 0 is the occupancy (the foreground fraction uses only it)
        if self.crop_size is None:
            return dense
        _, dx, dy, dz = dense.shape
        cx, cy, cz = self.crop_size
        if cx > dx or cy > dy or cz > dz:
            return dense
        for _ in range(self.max_crop_tries):
            x0 = torch.randint(0, dx - cx + 1, (1,)).item()
            y0 = torch.randint(0, dy - cy + 1, (1,)).item()
            z0 = torch.randint(0, dz - cz + 1, (1,)).item()
            crop = dense[:, x0:x0 + cx, y0:y0 + cy, z0:z0 + cz]
            if self.min_fg_fraction <= 0.0:
                return crop
            fg = crop[:1].float().mean().item()
            if fg >= self.min_fg_fraction:
                return crop
        # Warning: Could not find crop meeting min_fg_fraction constraint
        return crop

    def _random_flip_dense(self, dense: torch.Tensor) -> torch.Tensor:
        # dense shape: (C, X, Y, Z)
        for dim in (1, 2, 3):
            if torch.rand(1).item() > 0.5:
                dense = torch.flip(dense, dims=(dim,))
        return dense

    def _random_rotate_90_dense(self, dense: torch.Tensor) -> torch.Tensor:
        # dense shape: (C, X, Y, Z), rotate only along equal-size planes
        _, x, y, z = dense.shape
        valid_dims = []
        if x == y:
            valid_dims.append((1, 2))
        if x == z:
            valid_dims.append((1, 3))
        if y == z:
            valid_dims.append((2, 3))

        if not valid_dims:
            return dense

        dims = valid_dims[torch.randint(0, len(valid_dims), (1,)).item()]
        k = torch.randint(0, 4, (1,)).item()
        if k > 0:
            dense = torch.rot90(dense, k=k, dims=dims)
        return dense

    def _skeleton_mask(self, filename: str, occupancy: torch.Tensor) -> torch.Tensor:
        """(1, X, Y, Z) uint8 mask, 1 at the cached skeleton coordinates of `filename`."""
        coords = torch.from_numpy(self.skeleton_coords[str(filename)]).long()
        mask = torch.zeros_like(occupancy)
        mask[0, coords[:, 0], coords[:, 1], coords[:, 2]] = 1
        return mask

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        # Invoke the parent to get filename
        filename = self.files[i]
        # Load the dense occupancy from the original NIfTI file
        dense_nii = nib.load(os.path.join(self.cfg.data.processed_dir_isotropic_cropped, os.path.basename(filename)))
        dense = torch.from_numpy(dense_nii.get_fdata().astype(np.uint8).transpose(2, 1, 0)).unsqueeze(0)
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
