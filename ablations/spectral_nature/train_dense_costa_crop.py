"""
Training script for the dense COSTA crop VAE (MAISI AutoencoderKL) of the spectral-nature ablation.

    L = DiceCE(sigmoid(logits), occupancy)
      + lambda * mean_{v in skeleton(GT)} BCE(logit(v), 1)
      + vae_weight * KL

skeleton(GT) is the bare skimage.morphology.skeletonize of the GT crop (no dilation), the same
skeleton as the sparse COSTA VAE (costa_crop_dataset.ensure_costa_skeleton_cache); lambda is
`training.skeleton_weight`. Validation (best.ckpt selection) uses DiceCE and the KL only; the
skeleton term is computed and logged but not added.
"""
from __future__ import annotations

import os
from typing import Dict

import torch
import torch.nn.functional as F
from monai.apps.generation.maisi.networks.autoencoderkl_maisi import AutoencoderKlMaisi
from monai.losses import DiceCELoss
from omegaconf import OmegaConf
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from environment_setup import load_config
from ablations.spectral_nature.costa_crop_dataset import CostaCropDenseDataset, dense_collate_fn
from dense_conv_baseline.trainer import model_params


def kl_loss(z_mu: torch.Tensor, z_sigma: torch.Tensor) -> torch.Tensor:
    eps = 1e-10
    loss = 0.5 * torch.sum(
        z_mu.pow(2) + z_sigma.pow(2) - torch.log(z_sigma.pow(2) + eps) - 1,
        dim=list(range(1, len(z_sigma.shape))),
    )
    return torch.sum(loss) / loss.shape[0]


class CostaDenseVAETrainer:
    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.output_dir = self.cfg.ablation.costa_dense_output_dir
        os.makedirs(os.path.join(self.output_dir, "checkpoints"), exist_ok=True)

        params = dict(model_params)
        params["use_checkpointing"] = self.cfg.dense_vae_training.get("use_checkpointing", params["use_checkpointing"])
        self.vae = AutoencoderKlMaisi(**params).to(self.device)
        self.loss_fn = DiceCELoss(sigmoid=True)
        self.skeleton_weight = float(self.cfg.training.skeleton_weight)
        self.optimizer = AdamW(
            self.vae.parameters(),
            lr=self.cfg.dense_vae_training.lr,
            weight_decay=self.cfg.dense_vae_training.weight_decay,
        )
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=self.cfg.dense_vae_training.num_epochs,
            eta_min=self.cfg.dense_vae_training.lr * 0.01,
        )
        self.best_val_loss = float("inf")
        self.global_step = 0

        self.train_loader = self._loader("train")
        self.val_loader = self._loader("val")

    def _loader(self, split: str) -> DataLoader:
        is_train = split == "train"
        dataset = CostaCropDenseDataset(
            split=split,
            data_dir=self.cfg.ablation.costa_crop_loc,
            seed=self.cfg.dense_vae_training.seed,
            augment=is_train,
        )
        loader_kwargs = {
            "batch_size": 4 if is_train else 1,
            "shuffle": is_train,
            "num_workers": self.cfg.dense_vae_training.num_workers,
            "pin_memory": True,
            "collate_fn": dense_collate_fn,
        }
        if self.cfg.dense_vae_training.num_workers > 0:
            loader_kwargs["prefetch_factor"] = self.cfg.dense_vae_training.get("prefetch_factor", 2)
        return DataLoader(
            dataset,
            **loader_kwargs,
        )

    def _forward(self, dense: torch.Tensor) -> Dict[str, torch.Tensor]:
        z_mu, z_sigma = self.vae.encode(dense)
        z = self.vae.sampling(z_mu, z_sigma)
        return {"reconst_x": self.vae.decode(z), "kl_loss": kl_loss(z_mu, z_sigma)}

    def _run_epoch(self, loader: DataLoader, train: bool) -> Dict[str, float]:
        self.vae.train(mode=train)
        totals = {"loss": 0.0, "recon_loss": 0.0, "skeleton_loss": 0.0, "kl_loss": 0.0}
        for batch in loader:
            dense = batch["dense_occupancy"].to(self.device)
            skeleton_mask = batch["dense_skeleton"].to(self.device) > 0
            with torch.set_grad_enabled(train):
                outputs = self._forward(dense)
                recon_loss = self.loss_fn(outputs["reconst_x"], dense)
                logits = outputs["reconst_x"][skeleton_mask]
                skeleton_loss = F.binary_cross_entropy_with_logits(logits, torch.ones_like(logits))
                loss = recon_loss + self.cfg.dense_vae_training.vae_weight * outputs["kl_loss"]
                if train:
                    loss = loss + self.skeleton_weight * skeleton_loss
                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    if self.cfg.dense_vae_training.get("grad_clip", 0) > 0:
                        torch.nn.utils.clip_grad_norm_(
                            self.vae.parameters(),
                            self.cfg.dense_vae_training.grad_clip,
                        )
                    self.optimizer.step()
                    self.global_step += 1
            totals["loss"] += float(loss.item())
            totals["recon_loss"] += float(recon_loss.item())
            totals["skeleton_loss"] += float(skeleton_loss.item())
            totals["kl_loss"] += float(outputs["kl_loss"].item())
        return {k: v / max(len(loader), 1) for k, v in totals.items()}

    def save(self, name: str, epoch: int, log: bool = False) -> None:
        path = os.path.join(self.output_dir, "checkpoints", f"{name}.ckpt")
        torch.save(
            {
                "epoch": epoch,
                "global_step": self.global_step,
                "vae": self.vae.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
                "model_params": model_params,
                "config": OmegaConf.to_container(self.cfg, resolve=True),
            },
            path,
        )
        if log:
            tqdm.write(f"Saved {name} checkpoint to {path}")

    def train(self) -> None:
        epoch_bar = tqdm(range(1, self.cfg.dense_vae_training.num_epochs + 1), desc="Epochs")
        for epoch in epoch_bar:
            train_losses = self._run_epoch(self.train_loader, train=True)
            postfix = {
                "train_loss": f"{train_losses['loss']:.4f}",
                "train_recon": f"{train_losses['recon_loss']:.4f}",
                "train_skel": f"{train_losses['skeleton_loss']:.4f}",
                "train_kl": f"{train_losses['kl_loss']:.4f}",
            }
            if epoch % self.cfg.dense_vae_training.val_every == 0:
                with torch.no_grad():
                    val_losses = self._run_epoch(self.val_loader, train=False)
                postfix.update(
                    {
                        "val_loss": f"{val_losses['loss']:.4f}",
                        "val_recon": f"{val_losses['recon_loss']:.4f}",
                        "val_skel": f"{val_losses['skeleton_loss']:.4f}",
                        "val_kl": f"{val_losses['kl_loss']:.4f}",
                    }
                )
                if val_losses["loss"] < self.best_val_loss:
                    self.best_val_loss = val_losses["loss"]
                    self.save("best", epoch, log=True)
            epoch_bar.set_postfix(postfix)
            if epoch % self.cfg.dense_vae_training.save_every == 0:
                self.save(f"epoch_{epoch}", epoch)
            self.save("latest", epoch)
            self.scheduler.step()


def main() -> None:
    cfg = load_config()
    torch.manual_seed(cfg.dense_vae_training.seed)
    trainer = CostaDenseVAETrainer(cfg=cfg)
    trainer.train()


if __name__ == "__main__":
    main()
