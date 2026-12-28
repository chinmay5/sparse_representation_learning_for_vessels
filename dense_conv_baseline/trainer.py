from __future__ import annotations

import os
from typing import Dict, Optional

import numpy as np
import nibabel as nib
import torch
import torch.nn.functional as F
from monai.inferers import sliding_window_inference
from monai.apps.generation.maisi.networks.autoencoderkl_maisi import AutoencoderKlMaisi
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm
from omegaconf import OmegaConf
from monai.losses import DiceCELoss, DiceLoss

from environment_setup import load_config
from voxel_dataset import ensure_skeleton_cache
from .dataset import DenseVoxelDataset

model_params = {
            "spatial_dims": 3,
            "in_channels": 1,
            "out_channels": 1,
            "latent_channels": 2,
            "num_channels": (16, 32, 128, 256),
            "num_res_blocks": (2, 2, 2, 2),
            "norm_num_groups": 16,
            "norm_eps": 1e-6,
            "attention_levels": (False, False, False, False),
            "with_encoder_nonlocal_attn": False,
            "with_decoder_nonlocal_attn": False,
            "use_checkpointing": False,
            "use_convtranspose": False,
            "norm_float16": False,
            "num_splits": 1,
            "dim_split": 0,
            "use_flash_attention": True,
        }


def dense_collate_fn(batch):
    dense = torch.stack([b["dense_occupancy"] for b in batch], dim=0)
    collated = {
        "dense_occupancy": dense,
        "filename": [b["filename"] for b in batch],
    }
    if "skeleton" in batch[0]:
        collated["skeleton"] = torch.stack([b["skeleton"] for b in batch], dim=0)
    return collated


class DenseVAETrainer:
    def __init__(
        self,
        output_dir: str = "outputs/dense_vae_training",
        use_wandb: bool = False,
        use_amp: bool = False,
        resume_from: Optional[str] = None,
        config: Optional[OmegaConf] = None,
    ) -> None:
        self.config = load_config() if config is None else config
        self.output_dir = output_dir
        self.use_wandb = use_wandb
        self.use_amp = use_amp
        # lambda on the BCE over GT-skeleton voxels; 0 = DiceCE + KL only
        self.skeleton_weight = float(self.config.dense_vae_training.get("skeleton_weight", 0))
        if self.skeleton_weight < 0:
            raise ValueError(f"dense_vae_training.skeleton_weight must be >= 0, got {self.skeleton_weight}")

        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(os.path.join(output_dir, "checkpoints"), exist_ok=True)

        
        self.model_params = model_params

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.vae_dtype = torch.float32
        if self.use_amp:
            print("Disabling AMP to keep MAISI training in float32.")
            self.use_amp = False
        self.vae = AutoencoderKlMaisi(**self.model_params).to(device=self.device, dtype=self.vae_dtype)
        if self.device.type == "cuda":
            self.vae = self.vae.to(memory_format=torch.channels_last_3d)
            try:
                self.vae = torch.compile(self.vae)
            except Exception as exc:
                print(f"Warning: torch.compile failed for MAISI VAE ({exc}), continuing without compile.")

        self.scaler = torch.amp.GradScaler(enabled=self.use_amp)

        self.optimizer = AdamW(
            self.vae.parameters(),
            lr=float(self.config.dense_vae_training.lr),
            weight_decay=float(self.config.dense_vae_training.weight_decay),
        )
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=int(self.config.dense_vae_training.num_epochs),
            eta_min=float(self.config.dense_vae_training.lr) * 0.01,
        )

        self.current_epoch = 0
        self.global_step = 0
        self.best_val_loss = None

        if resume_from is not None:
            if not os.path.isabs(resume_from):
                raise ValueError(f"resume_from must be an absolute path: {resume_from}")
            self.resume_from_checkpoint(resume_from)

        self.train_loader = self._build_dataloader("train")
        self.val_loader = self._build_dataloader("val")
        self.loss_fn = DiceCELoss(
            sigmoid=True,
        )
        self.dice_loss = DiceLoss(sigmoid=True)

        if self.use_wandb:
            import wandb

            wandb.init(
                project="direct3d-s2-dense-vae",
                config=OmegaConf.to_container(self.config, resolve=True),
            )

    def _build_dataloader(self, split: str) -> DataLoader:
        is_train = split == "train"
        crop_size = self.config.dense_vae_training.get("crop_size", 128) if is_train else None
        min_fg = self.config.dense_vae_training.get("min_fg_fraction", 0.005) if is_train else 0.0
        skeleton_coords = None
        if is_train and self.skeleton_weight > 0:
            skeleton_coords = ensure_skeleton_cache(self.config, splits=("train",))["train"]
        dataset = DenseVoxelDataset(
            cfg=self.config,
            split=split,
            augment=True if is_train else False,
            crop_size=crop_size,
            min_fg_fraction=min_fg,
            skeleton_coords=skeleton_coords,
        )
        loader = DataLoader(
            dataset,
            batch_size=int(self.config.dense_vae_training.batch_size) if is_train else 1,  # Use batch size of 1 for validation
            shuffle=True if is_train else False,
            num_workers=int(self.config.dense_vae_training.num_workers),
            collate_fn=dense_collate_fn,
            pin_memory=True,
            persistent_workers=bool(self.config.dense_vae_training.num_workers),
            prefetch_factor=int(self.config.dense_vae_training.get("prefetch_factor", 2)),
            worker_init_fn=lambda _: torch.set_num_threads(1),
        )
        return loader

    def load_vae_checkpoint(self, checkpoint_path: str, strict: bool = True) -> Dict:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        self.vae.load_state_dict(checkpoint["vae"], strict=strict)
        self.vae.to(device=self.device, dtype=self.vae_dtype)
        self.vae.eval()
        return checkpoint

    def resume_from_checkpoint(self, checkpoint_path: str, strict: bool = True) -> Dict:
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.vae.load_state_dict(checkpoint["vae"], strict=strict)
        if "optimizer" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer"])
            for state in self.optimizer.state.values():
                for key, value in state.items():
                    if torch.is_tensor(value):
                        state[key] = value.to(self.device)
        if "scheduler" in checkpoint:
            self.scheduler.load_state_dict(checkpoint["scheduler"])
        if "scaler" in checkpoint:
            self.scaler.load_state_dict(checkpoint["scaler"])

        self.current_epoch = int(checkpoint.get("epoch", 0))
        self.global_step = int(checkpoint.get("global_step", 0))
        self.best_val_loss = checkpoint.get("best_val_loss", None)
        self.vae.to(device=self.device, dtype=self.vae_dtype)
        self.vae.train()
        print(f"Resumed from checkpoint: {checkpoint_path}")
        return checkpoint

    @staticmethod
    def skeleton_bce_loss(logits: torch.Tensor, skeleton: torch.Tensor) -> torch.Tensor:
        """Mean BCE(logit, 1) over the voxels of the GT skeleton mask; zero (with graph) if the mask is empty."""
        is_skeleton = skeleton > 0.5
        if is_skeleton.any():
            skeleton_logits = logits[is_skeleton]
            return F.binary_cross_entropy_with_logits(skeleton_logits, torch.ones_like(skeleton_logits))
        return logits.sum() * 0.0

    def _compute_loss(self, outputs, target, skeleton: Optional[torch.Tensor] = None):
        """DiceCE + 1e-3 * KL, plus skeleton_weight * skeleton BCE when a skeleton mask is given (training only)."""
        reconst_x = outputs["reconst_x"]
        target = target.to(device=reconst_x.device, dtype=reconst_x.dtype)
        recon_loss = self.loss_fn(reconst_x, target)
        total_loss = recon_loss + 1e-3 * outputs["kl_loss"]

        skeleton_loss_value = 0.0
        if skeleton is not None:
            skeleton = skeleton.to(device=reconst_x.device)
            skeleton_loss = self.skeleton_bce_loss(reconst_x, skeleton)
            total_loss = total_loss + self.skeleton_weight * skeleton_loss
            skeleton_loss_value = skeleton_loss.item()

        loss_dict = {
            "loss": total_loss.item(),
            "recon_loss": recon_loss.item(),
            "kl_loss": outputs["kl_loss"].item(),
            "skeleton_loss": skeleton_loss_value,
        }
        return total_loss, loss_dict

    @staticmethod
    def KL_loss(z_mu, z_sigma):
        """
        Compute the Kullback-Leibler (KL) divergence loss for a variational autoencoder (VAE).

        The KL divergence measures how one probability distribution diverges from a second, expected probability distribution.
        In the context of VAEs, this loss term ensures that the learned latent space distribution is close to a standard normal distribution.

        Args:
            z_mu (torch.Tensor): Mean of the latent variable distribution, shape [N,C,H,W,D] or [N,C,H,W].
            z_sigma (torch.Tensor): Standard deviation of the latent variable distribution, same shape as 'z_mu'.

        Returns:
            torch.Tensor: The computed KL divergence loss, averaged over the batch.
        """
        eps = 1e-10
        kl_loss = 0.5 * torch.sum(
            z_mu.pow(2) + z_sigma.pow(2) - torch.log(z_sigma.pow(2) + eps) - 1,
            dim=list(range(1, len(z_sigma.shape))),
        )
        return torch.sum(kl_loss) / kl_loss.shape[0]
    
    def _forward_vae(self, dense: torch.Tensor) -> Dict[str, torch.Tensor]:
        z_mu, z_sigma = self.vae.encode(dense)
        z = self.vae.sampling(z_mu, z_sigma)
        reconst_x = self.vae.decode(z)
        kl_loss = self.KL_loss(z_mu, z_sigma)
        return {"reconst_x": reconst_x, "kl_loss": kl_loss}

    def _infer_sliding_window(self, dense: torch.Tensor) -> torch.Tensor:
        roi_size = self.config.dense_vae_training.get("val_roi_size", None)
        if roi_size is None:
            roi_size = self.config.dense_vae_training.get("crop_size", 128)
        if isinstance(roi_size, int):
            roi_size = (roi_size, roi_size, roi_size)
        overlap = float(self.config.dense_vae_training.get("val_overlap", 0.25))
        sw_batch_size = int(self.config.dense_vae_training.get("val_sw_batch_size", 1))

        def _predictor(x: torch.Tensor) -> torch.Tensor:
            with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                outputs = self._forward_vae(x)
            return outputs["reconst_x"]

        reconst_x = sliding_window_inference(
            inputs=dense,
            roi_size=roi_size,
            sw_batch_size=sw_batch_size,
            predictor=_predictor,
            overlap=overlap,
            mode="gaussian",
        )
        return reconst_x

    @staticmethod
    def _save_nifti_xyz(volume_xyz: np.ndarray, output_path: str) -> None:
        volume_zyx = volume_xyz.transpose(2, 1, 0)
        affine = np.eye(4, dtype=np.float32)
        nib.save(nib.Nifti1Image(volume_zyx.astype(np.uint8), affine), output_path)


    def train_epoch(self) -> Dict:
        self.vae.train()
        epoch_losses = {"loss": 0.0, "recon_loss": 0.0, "kl_loss": 0.0, "skeleton_loss": 0.0}

        for batch in self.train_loader:
            dense = batch["dense_occupancy"].to(device=self.device, dtype=self.vae_dtype)
            skeleton = batch.get("skeleton")
            with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                outputs = self._forward_vae(dense)
                loss, loss_dict = self._compute_loss(outputs, dense, skeleton)

            self.optimizer.zero_grad(set_to_none=True)
            self.scaler.scale(loss).backward()
            if self.config.dense_vae_training.get("grad_clip", 0) > 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.vae.parameters(),
                    float(self.config.dense_vae_training.grad_clip),
                )
            self.scaler.step(self.optimizer)
            self.scaler.update()

            for key in epoch_losses:
                epoch_losses[key] += loss_dict[key]

            if self.use_wandb and self.global_step % 10 == 0:
                import wandb

                wandb.log({
                    "train/loss": loss_dict["loss"],
                    "train/recon_loss": loss_dict["recon_loss"],
                    "train/kl_loss": loss_dict["kl_loss"],
                    "train/skeleton_loss": loss_dict["skeleton_loss"],
                    "train/lr": self.optimizer.param_groups[0]["lr"],
                    "global_step": self.global_step,
                })

            self.global_step += 1

        num_batches = max(len(self.train_loader), 1)
        for key in epoch_losses:
            epoch_losses[key] /= num_batches
        return epoch_losses

    @torch.no_grad()
    def validate(self) -> Dict:
        self.vae.eval()
        val_losses = {"loss": 0.0, "recon_loss": 0.0, "kl_loss": 0.0}

        for batch in self.val_loader:
            dense = batch["dense_occupancy"].to(device=self.device, dtype=self.vae_dtype)
            use_sliding = bool(self.config.dense_vae_training.get("val_sliding_window", True))
            if use_sliding:
                reconst_x = self._infer_sliding_window(dense)
                target = dense.to(device=reconst_x.device, dtype=reconst_x.dtype)
                recon_loss = self.loss_fn(reconst_x, target)
                dice_loss = self.dice_loss(reconst_x, target)
                loss_dict = {
                    "loss": recon_loss.item(),
                    "recon_loss": recon_loss.item(),
                    "kl_loss": 0.0,
                    "dice_loss": dice_loss.item(),
                }
            else:
                with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                    outputs = self._forward_vae(dense)
                    _, loss_dict = self._compute_loss(outputs, dense)
            for key in val_losses:
                val_losses[key] += loss_dict[key]

        num_batches = max(len(self.val_loader), 1)
        for key in val_losses:
            val_losses[key] /= num_batches
        return val_losses

    def save_checkpoint(self, name: str = "latest", epoch_override: Optional[int] = None) -> None:
        checkpoint_path = os.path.join(self.output_dir, "checkpoints", f"{name}.ckpt")
        epoch_value = self.current_epoch if epoch_override is None else epoch_override
        checkpoint = {
            "epoch": epoch_value,
            "global_step": self.global_step,
            "best_val_loss": self.best_val_loss,
            "vae": self.vae.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "config": OmegaConf.to_container(self.config, resolve=True),
            "model_params": self.model_params,
        }
        torch.save(checkpoint, checkpoint_path)
        print(f"Saved checkpoint to {checkpoint_path}")

    def train(self) -> None:
        best_val_loss = self.best_val_loss
        num_epochs = int(self.config.dense_vae_training.num_epochs)
        val_every = int(self.config.dense_vae_training.val_every)
        save_every = int(self.config.dense_vae_training.save_every)
        print(f"Number of trainable parameters: {sum(p.numel() for p in self.vae.parameters() if p.requires_grad)}")

        pbar = tqdm(range(self.current_epoch, num_epochs), desc="Training")
        for epoch in pbar:
            train_losses = self.train_epoch()
            epoch_number = epoch + 1
            print(f"Epoch {self.current_epoch} | Train: {train_losses}")

            if val_every > 0 and (self.current_epoch + 1) % val_every == 0:
                val_losses = self.validate()
                print(f"Epoch {self.current_epoch} | Val: {val_losses}")
                # Save best model
                if best_val_loss is None or val_losses['loss'] < best_val_loss:
                    best_val_loss = val_losses['loss']
                    self.best_val_loss = best_val_loss
                    self.save_checkpoint('best', epoch_override=epoch_number)

            if save_every > 0 and (self.current_epoch + 1) % save_every == 0:
                self.save_checkpoint(name=f"epoch_{epoch_number}", epoch_override=epoch_number)

            pbar.set_postfix(train_loss=train_losses['loss'], best_val_loss=best_val_loss if best_val_loss is not None else -1)

            self.save_checkpoint(name="latest", epoch_override=epoch_number)
            self.scheduler.step()
            self.current_epoch = epoch_number

if __name__ == "__main__":
    cfg = load_config()
    output_dir = cfg.dense_vae_training.output_dir
    trainer = DenseVAETrainer(
        output_dir=output_dir,
        use_wandb=False,
        use_amp=False,
    )
    trainer.train()
    
    #trainer.run_inference(
    #    checkpoint_path=os.path.join(output_dir, "checkpoints", "best.ckpt"),
    #    threshold=0.5,
    #    output_dir=os.path.join(output_dir, "inference_results")
    #)

