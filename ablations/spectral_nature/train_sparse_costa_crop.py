"""
Training script for the sparse COSTA crop VAE of the spectral-nature ablation.

Same reconstruction loss as train_vae.py (the default VAE: occupancy + skeleton recall):

    y(v)  = 1 if the decoded voxel v is a GT voxel, else 0
    L     = mean_{v in decoded} BCE(logit(v), y(v))
          + lambda * mean_{v in decoded & skeleton(GT)} BCE(logit(v), 1)
          + vae_weight * KL

The first term is one mean over all decoded voxels. skeleton(GT) is the bare
skimage.morphology.skeletonize of the GT crop (no dilation), cached once per crop in
`ablation.costa_crop_loc` (costa_crop_dataset.ensure_costa_skeleton_cache). GT and skeleton
voxels without a decoded voxel have no logit and get no loss. lambda is
`training.skeleton_weight`. The loss terms come from train_vae.skeleton_recall_loss_terms.
Validation (best.ckpt selection) uses the first term and the KL only; the skeleton term is
computed and logged but not added.

Training setup: AdamW with a cosine schedule (training.*), random flips / rot90 applied to the
occupancy and skeleton coordinates together. Checkpoints (best / latest / epoch_XXXX) are written
to `ablation.costa_sparse_output_dir` (with the suffix _no_transformer for
model.type=sparse_vae_no_transformer_384).

Usage (from the repo root):
    python -m ablations.spectral_nature.train_sparse_costa_crop
"""
from __future__ import annotations

import os
from typing import Dict, Tuple

os.environ["SPARSE_ATTN_BACKEND"] = "xformers"

import torch
from omegaconf import OmegaConf
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from direct3d_s2.utils import instantiate_from_config
from environment_setup import load_config
from train_vae import skeleton_recall_loss_terms

from ablations.spectral_nature.costa_crop_dataset import CostaCropSparseDataset, sparse_collate_fn


def move_batch_to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    for key in (
        "sparse_occupancy",
        "sparse_index",
        "batch_idx",
        "target_sparse_occupancy",
        "target_sparse_index",
        "target_batch_idx",
        "skeleton_sparse_index",
        "skeleton_batch_idx",
    ):
        batch[key] = batch[key].to(device)
    return batch


class CostaSparseVAETrainer:
    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self.skeleton_weight = float(self.cfg.training.skeleton_weight)
        self.output_dir = self.cfg.ablation.costa_sparse_output_dir
        if self.cfg.model.type == "sparse_vae_no_transformer_384":
            print("model.type=sparse_vae_no_transformer_384: transformer layers are not constructed.")
            self.output_dir = f"{self.output_dir}_no_transformer"
        os.makedirs(os.path.join(self.output_dir, "checkpoints"), exist_ok=True)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._configure_model_for_crop()
        if self.cfg.model.type == "sparse_vae_384":
            self.vae = instantiate_from_config(self.cfg.model.sparse_vae_384).to(self.device)
        elif self.cfg.model.type == "sparse_vae_no_transformer_384":
            self.vae = instantiate_from_config(self.cfg.model.sparse_vae_no_transformer_384).to(self.device)
        else:
            raise ValueError(f"Unknown sparse COSTA VAE type: {self.cfg.model.type}")
        self.optimizer = AdamW(
            self.vae.parameters(),
            lr=self.cfg.training.lr,
            weight_decay=self.cfg.training.weight_decay,
        )
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=self.cfg.training.num_epochs,
            eta_min=self.cfg.training.lr * 0.01,
        )
        self.best_val_loss = float("inf")
        self.global_step = 0
        self.train_loader = self._loader("train")
        self.val_loader = self._loader("val")

    def _configure_model_for_crop(self) -> None:
        crop_resolution = tuple(int(v) for v in self.cfg.ablation.costa_crop_resolution)
        if len(set(crop_resolution)) != 1:
            raise ValueError(f"SparseOccupancyVAE expects a cubic crop, got {crop_resolution}.")
        if self.cfg.model.type == "sparse_vae_384":
            model_cfg = self.cfg.model.sparse_vae_384
        elif self.cfg.model.type == "sparse_vae_no_transformer_384":
            model_cfg = self.cfg.model.sparse_vae_no_transformer_384
        else:
            raise ValueError(f"Unknown sparse COSTA VAE type: {self.cfg.model.type}")
        downsample_factor = 2 ** int(model_cfg.params.downsample_levels)
        if crop_resolution[0] % downsample_factor != 0:
            raise ValueError(
                f"Crop resolution {crop_resolution[0]} is not divisible by downsample factor {downsample_factor}."
            )
        model_cfg.params.resolution = crop_resolution[0] // downsample_factor
        model_cfg.params.chunk_size = 1

    def _loader(self, split: str) -> DataLoader:
        is_train = split == "train"
        dataset = CostaCropSparseDataset(
            split=split,
            data_dir=self.cfg.ablation.costa_crop_loc,
            seed=self.cfg.training.seed,
            augment=is_train,
        )
        loader_kwargs = {
            "batch_size": self.cfg.training.batch_size,
            "shuffle": is_train,
            "num_workers": self.cfg.training.num_workers,
            "pin_memory": True,
            "collate_fn": sparse_collate_fn,
        }
        if self.cfg.training.num_workers > 0:
            loader_kwargs["prefetch_factor"] = 4
        return DataLoader(
            dataset,
            **loader_kwargs,
        )

    def _loss(
        self,
        outputs: Dict[str, torch.Tensor],
        batch: Dict[str, torch.Tensor],
        include_skeleton_term: bool,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """BCE + skeleton_weight * skeleton BCE + vae_weight * KL; validation leaves the skeleton term out of the total."""
        terms = skeleton_recall_loss_terms(outputs, batch)
        bce_loss, skeleton_loss, kl = terms["recon_loss"], terms["skeleton_loss"], terms["kl_loss"]

        loss = bce_loss + self.cfg.training.vae_weight * kl
        if include_skeleton_term:
            loss = loss + self.skeleton_weight * skeleton_loss

        num_matched = int(terms["is_gt"].sum())
        num_target = terms["target_coords"].shape[0]
        return loss, {
            "loss": float(loss.item()),
            "bce_loss": float(bce_loss.item()),
            "skeleton_loss": float(skeleton_loss.item()),
            "kl_loss": float(kl.item()),
            "match_rate": num_matched / max(num_target, 1),
        }

    def _run_epoch(self, loader: DataLoader, train: bool) -> Dict[str, float]:
        self.vae.train(mode=train)
        totals = {
            "loss": 0.0,
            "bce_loss": 0.0,
            "skeleton_loss": 0.0,
            "kl_loss": 0.0,
            "match_rate": 0.0,
        }
        for batch in loader:
            batch = move_batch_to_device(batch, self.device)
            with torch.set_grad_enabled(train):
                outputs = self.vae(batch)
                loss, loss_dict = self._loss(outputs, batch, include_skeleton_term=train)
                if train:
                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    if self.cfg.training.get("grad_clip", 0) > 0:
                        torch.nn.utils.clip_grad_norm_(self.vae.parameters(), self.cfg.training.grad_clip)
                    self.optimizer.step()
                    self.global_step += 1
            for key in totals:
                totals[key] += loss_dict[key]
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
                "config": OmegaConf.to_container(self.cfg, resolve=True),
            },
            path,
        )
        if log:
            tqdm.write(f"Saved {name} checkpoint to {path}")

    def train(self) -> None:
        epoch_bar = tqdm(range(1, self.cfg.training.num_epochs + 1), desc="Epochs")
        for epoch in epoch_bar:
            train_losses = self._run_epoch(self.train_loader, train=True)
            postfix = {
                "train_loss": f"{train_losses['loss']:.4f}",
                "train_bce": f"{train_losses['bce_loss']:.4f}",
                "train_skel": f"{train_losses['skeleton_loss']:.4f}",
                "train_kl": f"{train_losses['kl_loss']:.4f}",
                "train_match": f"{train_losses['match_rate']:.4f}",
            }
            if epoch % self.cfg.training.val_every == 0:
                with torch.no_grad():
                    val_losses = self._run_epoch(self.val_loader, train=False)
                postfix.update(
                    {
                        "val_loss": f"{val_losses['loss']:.4f}",
                        "val_bce": f"{val_losses['bce_loss']:.4f}",
                        "val_skel": f"{val_losses['skeleton_loss']:.4f}",
                        "val_kl": f"{val_losses['kl_loss']:.4f}",
                        "val_match": f"{val_losses['match_rate']:.4f}",
                    }
                )
                if val_losses["loss"] < self.best_val_loss:
                    self.best_val_loss = val_losses["loss"]
                    self.save("best", epoch, log=True)
            epoch_bar.set_postfix(postfix)
            if epoch % self.cfg.training.save_every == 0:
                self.save(f"epoch_{epoch}", epoch)
            self.save("latest", epoch)
            self.scheduler.step()


def main() -> None:
    cfg = load_config()
    torch.manual_seed(cfg.training.seed)
    if cfg.training.skeleton_weight < 0:
        raise ValueError(f"training.skeleton_weight must be >= 0, got {cfg.training.skeleton_weight}")
    print(f"skeleton_weight={cfg.training.skeleton_weight}")
    trainer = CostaSparseVAETrainer(cfg=cfg)
    trainer.train()


if __name__ == "__main__":
    main()
