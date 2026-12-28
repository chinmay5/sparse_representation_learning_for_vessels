"""Paired bottleneck occupancy and sparse VAE features for two-stage diffusion."""

import torch
from torch import nn
from torch.utils.data import Dataset
from tqdm import tqdm

from .anatomy_augmentation import augment_copy


class LatentDataset(Dataset):
    """Encode each source scan and its augmented copies once; cache posteriors on the CPU.

    ``source`` follows ``NiftiSegOccupancyDatasetSparse``: each item supplies
    ``coords`` (N, 3) in XYZ order and ``filename``; occupancy values are ones.
    The caller loads the VAE checkpoint, moves it to the encoding device, and
    puts it in eval mode. The VAE is not retained by this dataset.

    Every scan is cached as is plus ``augmentation.copies`` anatomy-augmented
    copies (``anatomy_augmentation.augment_copy``, inside the full-resolution
    XYZ grid ``shape_xyz``), so the dataset has ``(copies + 1) * len(source)``
    items. The copies are seeded per scan and copy index, so they are the same
    on every run and in the dense baseline.

    ``grid_shape`` is the bottleneck shape in XYZ order, not the NIfTI shape.
    Each access returns binary ``occupancy`` (1, X, Y, Z), integer ``coords``
    (N, 3), and freshly sampled ``features`` (N, C). Occupancy comes from the
    encoder's coordinates, independently of feature magnitudes.
    """

    def __init__(
        self,
        source: Dataset,
        vae: nn.Module,
        shape_xyz: tuple[int, int, int],
        grid_shape: tuple[int, int, int],
        augmentation,
    ):
        self.grid_shape = tuple(grid_shape)
        self._posteriors = []
        device = next(vae.parameters()).device
        for index in tqdm(range(len(source)), desc="Caching VAE posteriors"):
            sample = source[index]
            coords = sample["coords"].to(device)
            self._posteriors.append(self._encode(coords, vae))
            for copy_index in range(1, augmentation.copies + 1):
                augmented = augment_copy(coords, shape_xyz, sample["filename"], copy_index, augmentation)
                self._posteriors.append(self._encode(augmented, vae))

    @staticmethod
    @torch.no_grad()
    def _encode(coords: torch.Tensor, vae: nn.Module) -> tuple:
        """Encode one voxel set on its device; return CPU coords, posterior mean and std."""
        coords = coords.to(torch.int32)
        batch = {
            "sparse_index": coords,
            "sparse_occupancy": torch.ones((len(coords), 1), device=coords.device),
            "batch_idx": torch.zeros(len(coords), dtype=torch.long, device=coords.device),
        }
        latent, posterior = vae.encode(batch, sample_posterior=False)
        return (
            latent.coords[:, 1:].detach().to(device="cpu", dtype=torch.int32).contiguous(),
            posterior.mean.detach().to(device="cpu", dtype=torch.float32).contiguous(),
            posterior.std.detach().to(device="cpu", dtype=torch.float32).contiguous(),
        )

    def __len__(self) -> int:
        return len(self._posteriors)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        coords, mean, std = self._posteriors[index]
        occupancy = torch.zeros((1, *self.grid_shape), dtype=torch.float32)
        x, y, z = coords.long().unbind(dim=1)
        occupancy[0, x, y, z] = 1.0
        return {
            "occupancy": occupancy,
            "coords": coords.clone(),
            "features": mean + std * torch.randn_like(std),
        }


def collate_latents(samples: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Stack occupancy and concatenate features with (batch, x, y, z) coordinates.

    Rows from each sample stay contiguous, as required by Direct3D-S2's
    SparseTensor. Coordinates and features retain the same ordering.
    """
    coords = []
    for batch_index, sample in enumerate(samples):
        xyz = sample["coords"]
        batch_column = torch.full((len(xyz), 1), batch_index, dtype=xyz.dtype)
        coords.append(torch.cat((batch_column, xyz), dim=1))
    return {
        "occupancy": torch.stack([sample["occupancy"] for sample in samples]),
        "coords": torch.cat(coords),
        "features": torch.cat([sample["features"] for sample in samples]),
    }
