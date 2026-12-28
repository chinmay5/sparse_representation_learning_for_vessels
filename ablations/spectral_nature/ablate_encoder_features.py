"""
Encoder-feature ablation of the sparse COSTA crop VAE: the encoder features at the active bottleneck sites are
replaced by a fixed feature (`ablate_encoder_features.constant_feature`), and only the decoder is trained, with the
loss of train_sparse_costa_crop.py without KL. Then best.ckpt is evaluated on the test split.

Usage (from the repo root; main() runs train() then run_inference()):
    python -m ablations.spectral_nature.ablate_encoder_features
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, Tuple

os.environ["SPARSE_ATTN_BACKEND"] = "xformers"

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from dense_conv_baseline.trainer import DenseVAETrainer
from direct3d_s2.models.autoencoders.decoder import SparseOccupancyDecoder
from direct3d_s2.modules import sparse as sp
from environment_setup import PROJECT_ROOT_DIR, load_file_config
from inference_vae_ours import _sparse_logits_to_dense_xyz
from metrics.segmentation import betti_errors, cldice_score, dice_score
from train_vae import coords_in

from ablations.spectral_nature.costa_crop_dataset import (
    CostaCropDenseDataset,
    CostaCropSparseDataset,
    sparse_collate_fn,
)
from ablations.spectral_nature.train_sparse_costa_crop import move_batch_to_device

LOCAL_CONFIG_PATH = os.path.join(PROJECT_ROOT_DIR, "ablations", "spectral_nature", "ablate_encoder_features.yaml")


def constant_latent_output_dir(cfg) -> str:
    """Output folder of the ablation: `ablation.costa_sparse_output_dir` with the suffix _constant_latent."""
    return f"{cfg.ablation.costa_sparse_output_dir}_constant_latent"


def build_decoder(cfg) -> SparseOccupancyDecoder:
    """The decoder of SparseOccupancyVAE (model.sparse_vae_384) with the resolution set for the crop and chunk_size=1."""
    if cfg.model.type != "sparse_vae_384":
        raise ValueError(f"The encoder-feature ablation uses model.type=sparse_vae_384, got {cfg.model.type}.")
    params = cfg.model.sparse_vae_384.params
    crop_resolution = tuple(int(v) for v in cfg.ablation.costa_crop_resolution)
    if len(set(crop_resolution)) != 1:
        raise ValueError(f"SparseOccupancyDecoder expects a cubic crop, got {crop_resolution}.")
    downsample_factor = 2 ** int(params.downsample_levels)
    if crop_resolution[0] % downsample_factor != 0:
        raise ValueError(
            f"Crop resolution {crop_resolution[0]} is not divisible by downsample factor {downsample_factor}."
        )
    return SparseOccupancyDecoder(
        resolution=crop_resolution[0] // downsample_factor,
        model_channels=params.model_channels_decoder,
        latent_channels=params.embed_dim,
        num_blocks=params.num_blocks_decoder,
        num_heads=params.num_heads_decoder,
        num_head_channels=params.num_head_channels_decoder,
        out_channels=params.out_channels,
        use_fp16=params.use_fp16,
        use_checkpoint=params.use_checkpoint,
        chunk_size=1,
        downsample_levels=params.downsample_levels,
    )


def constant_latent(
    sparse_index: torch.Tensor,
    batch_idx: torch.Tensor,
    cfg,
    device: torch.device,
) -> sp.SparseTensor:
    """Latent SparseTensor with the constant feature at every active bottleneck site of the batch."""
    downsample_factor = 2 ** cfg.model.sparse_vae_384.params.downsample_levels
    sites = torch.cat([batch_idx.unsqueeze(-1), sparse_index // downsample_factor], dim=-1)
    sites = torch.unique(sites, dim=0).int()
    constant_feature = torch.tensor(list(cfg.ablate_encoder_features.constant_feature), dtype=torch.float32, device=device)
    feats = constant_feature.repeat(sites.shape[0], 1)
    return sp.SparseTensor(feats, sites)


def reconstruction_loss_terms(reconst_x: sp.SparseTensor, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """
    recon_loss (single-mean BCE over all decoded voxels) and skeleton_loss (BCE on decoded skeleton voxels),
    plus target_coords and is_gt (the decoded voxels that are GT voxels).
    """
    pred_coords = reconst_x.coords.to(torch.int64)
    logits = reconst_x.feats.squeeze(-1)
    device = logits.device
    if pred_coords.shape[0] == 0:
        raise ValueError("No predicted voxels. Check model output.")

    target_coords = torch.cat(
        [batch["target_batch_idx"].unsqueeze(-1), batch["target_sparse_index"]], dim=-1
    ).to(device=device, dtype=torch.int64)
    is_gt = coords_in(pred_coords, target_coords)
    if not is_gt.any():
        raise ValueError("No matched voxels. Check model output and chunking.")

    skeleton_coords = torch.cat(
        [batch["skeleton_batch_idx"].unsqueeze(-1), batch["skeleton_sparse_index"]], dim=-1
    ).to(device=device, dtype=torch.int64)
    is_skeleton = coords_in(pred_coords, skeleton_coords)

    recon_loss = F.binary_cross_entropy_with_logits(logits, is_gt.to(logits.dtype))
    skeleton_loss = F.binary_cross_entropy_with_logits(logits[is_skeleton], torch.ones_like(logits[is_skeleton]))
    return {
        "recon_loss": recon_loss,
        "skeleton_loss": skeleton_loss,
        "target_coords": target_coords,
        "is_gt": is_gt,
    }


class ConstantLatentDecoderTrainer:
    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self.skeleton_weight = float(self.cfg.training.skeleton_weight)
        self.output_dir = constant_latent_output_dir(self.cfg)
        os.makedirs(os.path.join(self.output_dir, "checkpoints"), exist_ok=True)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.decoder = build_decoder(self.cfg).to(self.device)
        self.optimizer = AdamW(
            self.decoder.parameters(),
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
        return DataLoader(dataset, **loader_kwargs)

    def _loss(
        self,
        reconst_x: sp.SparseTensor,
        batch: Dict[str, torch.Tensor],
        include_skeleton_term: bool,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """BCE + skeleton_weight * skeleton BCE; validation leaves the skeleton term out of the total."""
        terms = reconstruction_loss_terms(reconst_x, batch)
        bce_loss, skeleton_loss = terms["recon_loss"], terms["skeleton_loss"]

        loss = bce_loss
        if include_skeleton_term:
            loss = loss + self.skeleton_weight * skeleton_loss

        num_matched = int(terms["is_gt"].sum())
        num_target = terms["target_coords"].shape[0]
        return loss, {
            "loss": float(loss.item()),
            "bce_loss": float(bce_loss.item()),
            "skeleton_loss": float(skeleton_loss.item()),
            "match_rate": num_matched / max(num_target, 1),
        }

    def _run_epoch(self, loader: DataLoader, train: bool) -> Dict[str, float]:
        self.decoder.train(mode=train)
        totals = {"loss": 0.0, "bce_loss": 0.0, "skeleton_loss": 0.0, "match_rate": 0.0}
        for batch in loader:
            batch = move_batch_to_device(batch, self.device)
            with torch.set_grad_enabled(train):
                latent = constant_latent(batch["sparse_index"], batch["batch_idx"], self.cfg, self.device)
                reconst_x = self.decoder(latent)
                loss, loss_dict = self._loss(reconst_x, batch, include_skeleton_term=train)
                if train:
                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    if self.cfg.training.get("grad_clip", 0) > 0:
                        torch.nn.utils.clip_grad_norm_(self.decoder.parameters(), self.cfg.training.grad_clip)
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
                "decoder": self.decoder.state_dict(),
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


def load_decoder(checkpoint_path: str, device: torch.device) -> Tuple[SparseOccupancyDecoder, object]:
    """The decoder and the config stored in the checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    checkpoint_cfg = OmegaConf.create(checkpoint["config"])
    decoder = build_decoder(checkpoint_cfg).to(device)
    decoder.load_state_dict(checkpoint["decoder"], strict=True)
    decoder.eval()
    return decoder, checkpoint_cfg


@torch.inference_mode()
def run_inference(cfg) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sparse_dataset = CostaCropSparseDataset(
        split="test",
        data_dir=cfg.ablation.costa_crop_loc,
        seed=cfg.training.seed,
        augment=False,
    )
    dense_dataset = CostaCropDenseDataset(
        split="test",
        data_dir=cfg.ablation.costa_crop_loc,
        seed=cfg.training.seed,
        augment=False,
    )
    output_dir = Path(constant_latent_output_dir(cfg))
    checkpoint_path = str(output_dir / "checkpoints" / "best.ckpt")
    decoder, checkpoint_cfg = load_decoder(checkpoint_path, device)
    inference_dir = output_dir / "inference"
    inference_dir.mkdir(parents=True, exist_ok=True)
    crop_resolution = tuple(int(v) for v in cfg.ablation.costa_crop_resolution)
    threshold = float(cfg.ablation.costa_inference_threshold)

    dice_scores = []
    cldice_scores = []
    betti0_errors = []
    betti1_errors = []
    for sparse_sample, dense_sample in tqdm(zip(sparse_dataset, dense_dataset), total=len(sparse_dataset), desc="Constant-latent test inference"):
        coords = sparse_sample["coords"].to(device)
        batch_idx = torch.zeros(coords.shape[0], dtype=torch.long, device=device)
        latent = constant_latent(coords, batch_idx, checkpoint_cfg, device)
        reconst_x = decoder(latent)
        pred_xyz = _sparse_logits_to_dense_xyz(
            coords_xyz=reconst_x.coords[:, 1:].detach().cpu().numpy(),
            logits=reconst_x.feats.detach().cpu().numpy(),
            shape_xyz=crop_resolution,
            threshold=threshold,
        )
        gt_xyz = dense_sample["dense_occupancy"].squeeze(0).numpy().astype(np.uint8)

        dice = dice_score(pred_xyz, gt_xyz)
        cldice = cldice_score(pred_xyz, gt_xyz)
        betti0_error, betti1_error = betti_errors(pred_xyz, gt_xyz)
        dice_scores.append(dice)
        cldice_scores.append(cldice)
        betti0_errors.append(betti0_error)
        betti1_errors.append(betti1_error)

        safe_name = Path(os.path.basename(sparse_sample["filename"])).name.replace(".nii.gz", "").replace(".nii", "")
        DenseVAETrainer._save_nifti_xyz(pred_xyz, str(inference_dir / f"{safe_name}_pred.nii.gz"))
        DenseVAETrainer._save_nifti_xyz(gt_xyz, str(inference_dir / f"{safe_name}_gt.nii.gz"))
        print(
            f"{safe_name} | DICE: {dice:.3f} | clDICE: {cldice:.3f} | "
            f"Betti0 Error: {betti0_error} | Betti1 Error: {betti1_error}"
        )

    print(
        f"Mean | DICE: {float(np.mean(dice_scores)):.3f} | "
        f"clDICE: {float(np.mean(cldice_scores)):.3f} | "
        f"Betti0 Error: {float(np.mean(betti0_errors)):.3f} | "
        f"Betti1 Error: {float(np.mean(betti1_errors)):.3f}"
    )


def train(cfg) -> None:
    torch.manual_seed(cfg.training.seed)
    if cfg.training.skeleton_weight < 0:
        raise ValueError(f"training.skeleton_weight must be >= 0, got {cfg.training.skeleton_weight}")
    print(f"skeleton_weight={cfg.training.skeleton_weight}")
    trainer = ConstantLatentDecoderTrainer(cfg=cfg)
    trainer.train()



if __name__ == "__main__":
    cfg = OmegaConf.merge(
            load_file_config(),
            OmegaConf.load(LOCAL_CONFIG_PATH),
            OmegaConf.from_cli(sys.argv[1:]),
        )
    # train(cfg)
    run_inference(cfg)
