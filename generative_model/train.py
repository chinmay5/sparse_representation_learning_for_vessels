"""Flow matching for the two diffusion stages, with t=0 noise and t=1 data.

Both stages use x_t = (1 - t) * noise + t * data and velocity data - noise.
The endpoints are exact: no residual noise term or timestep clipping.
Models apply the timestep embedding scale; losses pass t in [0, 1].

AdamW (lr=1e-4, weight_decay=0) and logit-normal time
sampling follow TRELLIS. Its time direction is reversed here, so the normal
mean changes from +1 to -1. Gradient clipping uses this project's fixed
norm limit of 1 rather than TRELLIS's adaptive percentile rule.
https://github.com/microsoft/TRELLIS/blob/main/configs/generation/slat_flow_txt_dit_B_64l8p2_fp16.json
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

import direct3d_s2.modules.sparse as sp


def _sample_times(batch_size: int, device: torch.device) -> torch.Tensor:
    """Reverse TRELLIS's logit-normal schedule to our noise-to-data direction."""
    return torch.sigmoid(torch.randn(batch_size, device=device) - 1.0)


class OccupancyFlowLoss(nn.Module):
    """Velocity MSE over the dense bottleneck occupancy grid."""

    def forward(self, model: nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        data = batch["occupancy"].to(next(model.parameters()).device, non_blocking=True)
        t = _sample_times(len(data), data.device)
        noise = torch.randn_like(data)
        time = t[:, None, None, None, None]
        x_t = (1 - time) * noise + time * data
        return F.mse_loss(model(x_t, t), data - noise)


class FeatureFlowLoss(nn.Module):
    """Velocity MSE over normalized features on the VAE's fixed coordinates.

    mean and std are per-channel statistics from this project's training
    latents, each with shape (C,). They are saved with the loss state so
    generation can undo normalization before passing features to the VAE.
    The MSE averages over all active feature values, as in TRELLIS.
    """

    def __init__(self, mean: torch.Tensor, std: torch.Tensor):
        super().__init__()
        self.register_buffer("mean", mean.detach().float().clone())
        self.register_buffer("std", std.detach().float().clone())

    def forward(self, model: nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        coords = batch["coords"].to(self.mean.device, non_blocking=True)
        features = batch["features"].to(self.mean.device, non_blocking=True)
        data = (features - self.mean) / self.std
        t = _sample_times(len(batch["occupancy"]), data.device)
        time = t[coords[:, 0].long(), None]
        noise = torch.randn_like(data)
        x_t = sp.SparseTensor((1 - time) * noise + time * data, coords)
        return F.mse_loss(model(x_t, t).feats, data - noise)


class FlowMatchingTrainer:
    """Train one stage in float32 using batches from collate_latents.

    Construct and place the model on its device before creating the trainer.
    Use OccupancyFlowLoss for stage one or FeatureFlowLoss for stage two.
    Each stage has its own trainer, optimizer, and checkpoint path.
    Validation and generation are separate from this training loop.
    """

    def __init__(
        self,
        model: nn.Module,
        loss_fn: nn.Module,
        *,
        lr: float = 1e-4,
        max_grad_norm: float = 1.0,
    ):
        self.model = model
        self.loss_fn = loss_fn.to(next(model.parameters()).device)
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
        self.max_grad_norm = max_grad_norm
        self.epoch = 0
        self.step = 0

    def train_epoch(self, loader: DataLoader) -> float:
        self.model.train()
        total_loss = 0.0
        for batch in loader:
            self.optimizer.zero_grad(set_to_none=True)
            loss = self.loss_fn(self.model, batch)
            loss.backward()
            nn.utils.clip_grad_norm_(
                self.model.parameters(), self.max_grad_norm, error_if_nonfinite=True
            )
            self.optimizer.step()
            self.step += 1
            total_loss += loss.detach().item()
        mean_loss = total_loss / len(loader)
        self.epoch += 1
        return mean_loss

    def fit(self, loader: DataLoader, epochs: int, checkpoint_path: str | Path) -> None:
        """Train until the total epoch count reaches epochs; save after each epoch."""
        progress = tqdm(range(self.epoch, epochs), desc=type(self.loss_fn).__name__)
        for _ in progress:
            loss = self.train_epoch(loader)
            progress.set_postfix(epoch=self.epoch, loss=f"{loss:.6f}")
            self.save(checkpoint_path)

    def save(self, path: str | Path) -> None:
        """Atomically replace the checkpoint after writing model and training state."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(
            {
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "loss": self.loss_fn.state_dict(),
                "epoch": self.epoch,
                "step": self.step,
                "max_grad_norm": self.max_grad_norm,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all(),
            },
            temporary,
        )
        temporary.replace(path)

    def load(self, path: str | Path) -> None:
        """Resume into an identically constructed model and loss at an epoch boundary.

        Restores Torch RNG state. Custom DataLoader generators and persistent
        worker RNG states are owned by the caller, not stored in this checkpoint.
        """
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state["model"])
        self.loss_fn.load_state_dict(state["loss"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.max_grad_norm = state["max_grad_norm"]
        self.epoch = state["epoch"]
        self.step = state["step"]
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
