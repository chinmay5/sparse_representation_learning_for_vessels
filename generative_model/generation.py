"""Occupancy flow -> sparse feature flow -> sparse VAE decoding.

Uses Euler integration as in TRELLIS, with our noise-to-data time direction.
https://github.com/microsoft/TRELLIS/blob/main/trellis/pipelines/samplers/flow_euler.py
"""

from __future__ import annotations

import torch
from torch import nn

import direct3d_s2.modules.sparse as sp


@torch.no_grad()
def sample_flow(
    model: nn.Module,
    noise: torch.Tensor | sp.SparseTensor,
    num_steps: int = 50,
) -> torch.Tensor | sp.SparseTensor:
    """Integrate velocity from t=0 to t=1 using a positive number of Euler steps.

    noise already has the required shape, device, and dtype. Sparse inputs
    retain their coordinates. The model receives unscaled times in [0, 1).
    """
    model.eval()
    x = noise
    dt = 1.0 / num_steps
    for step in range(num_steps):
        t = torch.full((x.shape[0],), step * dt, device=x.device, dtype=torch.float32)
        x = x + dt * model(x, t)
    return x


@torch.no_grad()
def sample_occupancy(
    model: nn.Module,
    grid_shape: tuple[int, int, int],
    num_steps: int = 50,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample one continuous occupancy grid with shape (1, 1, X, Y, Z).

    Values approximate the binary training targets; they are not logits and
    do not need a sigmoid. generator must match the model's device.
    """
    parameter = next(model.parameters())
    noise = torch.randn(
        (1, 1, *grid_shape), device=parameter.device, dtype=parameter.dtype, generator=generator
    )
    return sample_flow(model, noise, num_steps)


@torch.no_grad()
def sample_features(
    model: nn.Module,
    coords: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    num_steps: int = 50,
    generator: torch.Generator | None = None,
) -> sp.SparseTensor:
    """Sample features on fixed (batch, x, y, z) coordinates, then denormalize.

    mean and std are the training statistics stored in the feature checkpoint's
    loss state. Every sample must have occupied coordinates, grouped by sample.
    """
    parameter = next(model.parameters())
    coords = coords.to(device=parameter.device, dtype=torch.int32)
    noise = torch.randn(
        (len(coords), model.latent_channels),
        device=parameter.device, dtype=parameter.dtype, generator=generator,
    )
    latents = sample_flow(model, sp.SparseTensor(noise, coords), num_steps)
    features = latents.feats * std.to(latents.feats) + mean.to(latents.feats)
    return latents.replace(features)


@torch.no_grad()
def generate_sample(
    occupancy_model: nn.Module,
    feature_model: nn.Module,
    vae: nn.Module,
    grid_shape: tuple[int, int, int],
    feature_mean: torch.Tensor,
    feature_std: torch.Tensor,
    *,
    occupancy_steps: int = 50,
    feature_steps: int = 50,
    occupancy_threshold: float = 0.5,
    generator: torch.Generator | None = None,
) -> sp.SparseTensor:
    """Return one decoded volume as sparse occupancy logits in XYZ order.

    The caller loads model weights and provides the VAE bottleneck grid shape.
    The two flow models and generator use the same device. This function sets
    all models to eval mode and decoder.chunk_size=1 for full-volume decoding,
    matching this project's VAE inference path for rectangular volumes.
    """
    occupancy = sample_occupancy(occupancy_model, grid_shape, occupancy_steps, generator)
    coords = (occupancy[:, 0] >= occupancy_threshold).nonzero().int()
    latents = sample_features(feature_model, coords, feature_mean, feature_std, feature_steps, generator)
    vae.eval()
    vae.decoder.chunk_size = 1
    parameter = next(vae.parameters())
    latents = latents.to(device=parameter.device, dtype=parameter.dtype)
    return vae.decoder(latents, return_feat=False)
