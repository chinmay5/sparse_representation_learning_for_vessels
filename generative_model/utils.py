"""Provide feature statistics, checkpoint loading, and decoded volume export.
   compute_feature_stats : Is used for measuring training posterior statistics.
   load_flow_checkpoint : Is used for loading a trained flow model.
   load_vae_checkpoint : Is used for loading the configured VAE weights.
   logits_to_volume : Is used for rasterizing decoded sparse logits.
   save_volume : Is used for saving a generated uint8 NIfTI segmentation.
"""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from torch import nn

import direct3d_s2.modules.sparse as sp

from .dataset import LatentDataset


def compute_feature_stats(dataset: LatentDataset) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-channel statistics of the cached training posterior mixture.

    The cache holds the original and augmented scans, i.e. the training data.
    Each active voxel has equal weight, matching FeatureFlowLoss. Include the
    posterior variance because training samples features, not just their means.
    Two passes in float64 avoid subtracting large, nearly equal second moments.
    Returns CPU float32 tensors of shape (C,), without sampling the dataset.
    """
    posteriors = dataset._posteriors
    count = sum(len(mean) for _, mean, _ in posteriors)
    mean = sum(mu.double().sum(dim=0) for _, mu, _ in posteriors) / count
    variance = sum(
        (std.double().square() + (mu.double() - mean).square()).sum(dim=0)
        for _, mu, std in posteriors
    ) / count
    return mean.float(), variance.sqrt().float()


def load_flow_checkpoint(model: nn.Module, path: str | Path) -> dict[str, torch.Tensor]:
    """Load a flow model for inference and return its saved loss buffers.

    Construct the matching model and place it on its device before calling.
    Feature checkpoints return 'mean' and 'std' for generation; occupancy
    checkpoints return an empty dict. Use the trainer's load method to resume.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return checkpoint["loss"]


def load_vae_checkpoint(vae: nn.Module, path: str | Path) -> None:
    """Load this project's 'vae' checkpoint weights into a matching VAE.

    The caller constructs and places the VAE; caching and decoding use it frozen.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    vae.load_state_dict(checkpoint["vae"])
    vae.eval().requires_grad_(False)


def logits_to_volume(
    logits: sp.SparseTensor,
    shape_xyz: tuple[int, int, int],
    threshold: float = 0.5,
) -> torch.Tensor:
    """Convert one decoded sample to a binary CPU uint8 volume in model XYZ.

    shape_xyz is the full decoded shape, not the bottleneck shape. The decoder
    supplies one logit per coordinate; threshold is an occupancy probability.
    """
    occupied = logits.feats[:, 0].detach().sigmoid() >= threshold
    coords = logits.coords[occupied, 1:].detach().to(device="cpu", dtype=torch.long)
    volume = torch.zeros(shape_xyz, dtype=torch.uint8)
    x, y, z = coords.unbind(dim=1)
    volume[x, y, z] = 1
    return volume


def save_volume(volume_xyz: torch.Tensor, path: str | Path, affine: np.ndarray) -> None:
    """Save a binary uint8 volume in the dataset's native NIfTI axis order.

    Undo voxel_dataset.py's (2, 1, 0) transpose. affine must describe the saved
    native array, for example the affine from the corresponding dataset template.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    native_volume = volume_xyz.detach().cpu().numpy().transpose(2, 1, 0)
    nib.save(nib.Nifti1Image(native_volume.astype(np.uint8, copy=False), affine), path)
