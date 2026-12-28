"""
Training script for Direct3D-S2 Sparse VAE
This script trains the VAE on sparse voxel data (the default VAE: occupancy + skeleton recall).

Reconstruction loss:

    y(v)  = 1 if the decoded voxel v is a GT voxel, else 0
    L     = mean_{v in decoded} BCE(logit(v), y(v))
          + lambda * mean_{v in decoded & skeleton(GT)} BCE(logit(v), 1)
          + vae_weight * KL

The first term is one mean over all decoded voxels. skeleton(GT) is the bare
skimage.morphology.skeletonize of the GT (no dilation). GT and skeleton voxels
without a decoded voxel have no logit and get no loss. lambda is
`training.skeleton_weight`; 0 gives the plain occupancy VAE.
Validation (best.ckpt selection) uses the first term and the KL only; the skeleton
term is computed and logged but not added.

Training setup: AdamW with a cosine schedule (training.*), per-volume random flips and a
rot90 on the occupancy and skeleton coordinates together, RNGs seeded with training.seed and
non-deterministic kernels, persistent DataLoader workers. Checkpoints (best / latest /
epoch_XXXX) and the per-term loss log (loss_terms.csv) are written to the output directory.

Skeleton coordinates do not depend on lambda; they are cached once per volume in
`training.cache_file` next to the other caches (voxel_dataset.ensure_skeleton_cache),
so runs with different lambda share it.

Settings: block `training` of the project config (the keys skeleton_weight, output_dir, cache_file, build_cache_only,
debug_max_files, loss_log_file are specific to this script); override them with OmegaConf dotlist
arguments. The default VAE is `vae_checkpoint` of the project config, trained into
`training.output_dir`.
Usage (from the repo root):
    python train_vae.py training.build_cache_only=true
    python train_vae.py
    python train_vae.py training.skeleton_weight=0 training.output_dir=outputs/vae_bce_only
"""

import os
# export SPARSE_ATTN_BACKEND=xformers
os.environ['SPARSE_ATTN_BACKEND'] = 'xformers'
import csv
from direct3d_s2.utils.util import set_reproducible_seed
from environment_setup import PROJECT_ROOT_DIR, load_config
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
from tqdm import tqdm
from omegaconf import OmegaConf
from voxel_dataset import SkeletonOccupancyDatasetSparse, ensure_skeleton_cache, sparse_collate_fn
import wandb
from typing import Dict, List
import trimesh
from skimage import measure

from direct3d_s2.modules import sparse as sp
from direct3d_s2.utils import instantiate_from_config


LOSS_LOG_MEAN_COLUMNS = ('loss_total', 'loss_bce', 'loss_skeleton', 'loss_kl_weighted')
LOSS_LOG_COLUMNS = ('split', 'epoch', 'global_step', 'num_batches') + LOSS_LOG_MEAN_COLUMNS


def coords_in(query: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Bool mask over the rows of `query` (N,4) that also appear in `reference` (M,4)."""
    num_query = query.shape[0]
    _, inverse = torch.unique(torch.cat([query, reference], dim=0), dim=0, return_inverse=True)
    present = torch.zeros(inverse.max().item() + 1, dtype=torch.bool, device=query.device)
    present[inverse[num_query:]] = True
    return present[inverse[:num_query]]


def skeleton_recall_loss_terms(outputs, batch):
    """
    The loss terms as tensors (no logging): recon_loss (single-mean BCE over all decoded voxels),
    skeleton_loss (BCE on decoded skeleton voxels) and kl_loss (mean KL), plus pred_coords, target_coords
    and is_gt (the rows of pred_coords that are GT voxels).
    """
    reconst_x = outputs['reconst_x']
    posterior = outputs['posterior']

    pred_coords = reconst_x.coords.to(torch.int64)
    logits = reconst_x.feats.squeeze(-1)
    device = logits.device
    if pred_coords.shape[0] == 0:
        raise ValueError("No predicted voxels. Check model output.")

    target_coords = torch.cat(
        [batch['target_batch_idx'].unsqueeze(-1), batch['target_sparse_index']], dim=-1
    ).to(torch.int64).to(device)
    is_gt = coords_in(pred_coords, target_coords)
    if not is_gt.any():
        raise ValueError("No matched voxels. Check model output and chunking.")

    skeleton_coords = torch.cat(
        [batch['skeleton_batch_idx'].unsqueeze(-1), batch['skeleton_sparse_index']], dim=-1
    ).to(device=device, dtype=torch.int64)
    is_skeleton = coords_in(pred_coords, skeleton_coords)

    recon_loss = F.binary_cross_entropy_with_logits(logits, is_gt.to(logits.dtype))
    if is_skeleton.any():
        skeleton_loss = F.binary_cross_entropy_with_logits(
            logits[is_skeleton], torch.ones_like(logits[is_skeleton]))
    else:
        skeleton_loss = logits.sum() * 0.0
    kl_loss = posterior.kl(dims=(1,)).mean()
    return {
        'recon_loss': recon_loss, 'skeleton_loss': skeleton_loss, 'kl_loss': kl_loss,
        'pred_coords': pred_coords, 'target_coords': target_coords, 'is_gt': is_gt,
    }


class VAETrainer:
    """
    Trainer for Sparse VAE: one-mean BCE over all decoded voxels plus a BCE on decoded GT-skeleton voxels.
    """

    loss_log_mean_columns = LOSS_LOG_MEAN_COLUMNS  # a subclass may extend both tuples
    loss_log_columns = LOSS_LOG_COLUMNS
    
    def __init__(
        self,
        cfg,
        output_dir: str = 'outputs/vae_training',
        use_wandb: bool = False,
    ):
        self.config = cfg
        self.output_dir = output_dir
        self.use_wandb = use_wandb
        self.skeleton_weight = float(cfg.training.skeleton_weight)

        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'checkpoints'), exist_ok=True)
        
        # Initialize model
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.vae = self._build_vae()
        self.vae.to(self.device)
        
        # Initialize optimizer
        self.optimizer = AdamW(
            self.vae.parameters(),
            lr=self.config.training.lr,
            weight_decay=self.config.training.weight_decay,
        )
        
        # Initialize scheduler
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=self.config.training.num_epochs,
            eta_min=self.config.training.lr * 0.01,
        )
        
        # Initialize dataloaders
        self.train_loader = self._build_dataloader('train')
        self.val_loader = self._build_dataloader('val')
        
        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.loss_log_path = os.path.join(output_dir, cfg.training.loss_log_file)
        self._reset_term_stats()
        
        # Initialize wandb
        if self.use_wandb:
            wandb.init(
                project="direct3d-s2-vae",
                config=OmegaConf.to_container(self.config, resolve=True),
            )
    
    def _build_vae(self):
        """Build VAE model from config"""
        if self.config.model.type == 'sparse_vae_dense':
            vae = instantiate_from_config(self.config.model.dense_vae)
        elif self.config.model.type == 'sparse_vae_512':
            vae = instantiate_from_config(self.config.model.sparse_vae_512)
        elif self.config.model.type == 'sparse_vae_1024':
            vae = instantiate_from_config(self.config.model.sparse_vae_1024)
        elif self.config.model.type == 'sparse_vae_384':
            vae = instantiate_from_config(self.config.model.sparse_vae_384)
        elif self.config.model.type == 'sparse_vae_no_transformer_384':
            vae = instantiate_from_config(self.config.model.sparse_vae_no_transformer_384)
        else:
            raise ValueError(f"Unknown VAE type: {self.config.model.type}")
        return vae
    
    def _build_dataset(self, split: str) -> Dataset:
        """Dataset of a split: sparse occupancy plus the GT skeleton coordinates (subclasses can override it)."""
        skeleton_coords = ensure_skeleton_cache(self.config, splits=(split,))[split]
        return SkeletonOccupancyDatasetSparse(
            cfg=self.config,
            split=split,
            augment=(split == 'train'),
            skeleton_coords=skeleton_coords,
            max_files=self.config.training.debug_max_files,
        )

    def _build_dataloader(self, split: str) -> DataLoader:
        """Build dataloader for train/val split"""
        loader_kwargs = dict(
            batch_size=self.config.training.batch_size,
            shuffle=True if split == 'train' else False,
            num_workers=self.config.training.num_workers,
            pin_memory=True,
            prefetch_factor=4,
            persistent_workers=self.config.training.num_workers > 0,
        )

        dataset = self._build_dataset(split)
        loader = DataLoader(
            dataset,
            collate_fn=sparse_collate_fn,
            **loader_kwargs,
        )
        return loader

    def compute_loss_tensors(self, outputs, batch):
        """The loss terms as tensors (see skeleton_recall_loss_terms)."""
        return skeleton_recall_loss_terms(outputs, batch)

    def compute_loss(self, outputs, batch, include_skeleton_term: bool = True):
        """
        Single-mean BCE over all decoded voxels + skeleton_weight * skeleton BCE + vae_weight * KL.
        `include_skeleton_term=False` (validation) leaves the skeleton term out of the total;
        its value is still computed and returned. Subclasses can override it.
        """
        terms = self.compute_loss_tensors(outputs, batch)
        recon_loss, skeleton_loss, kl_loss = terms['recon_loss'], terms['skeleton_loss'], terms['kl_loss']
        pred_coords, target_coords, is_gt = terms['pred_coords'], terms['target_coords'], terms['is_gt']

        kl_weighted = self.config.training.vae_weight * kl_loss
        total_loss = recon_loss + kl_weighted
        if include_skeleton_term:
            total_loss = total_loss + self.skeleton_weight * skeleton_loss

        num_matched = int(is_gt.sum())
        num_target_unique = torch.unique(target_coords, dim=0).shape[0]
        loss_dict = {
            'loss': total_loss.item(),
            'recon_loss': recon_loss.item(),
            'kl_loss': kl_loss.item(),
            'skeleton_loss': skeleton_loss.item(),
            'match_rate': num_matched / num_target_unique * 100 if num_target_unique > 0 else 0.0,
            'num_pred': pred_coords.shape[0],
            'num_target': target_coords.shape[0],
            'num_matched': num_matched,
        }
        self._accumulate_terms({
            'loss_total': loss_dict['loss'],
            'loss_bce': loss_dict['recon_loss'],
            'loss_skeleton': loss_dict['skeleton_loss'],
            'loss_kl_weighted': kl_weighted.item(),
        })
        return total_loss, loss_dict

    # ---- per-term loss logging ----

    def _reset_term_stats(self) -> None:
        self.term_sums: Dict[str, float] = {}
        self.term_batches = 0

    def _accumulate_terms(self, terms: Dict[str, float]) -> None:
        for key, value in terms.items():
            self.term_sums[key] = self.term_sums.get(key, 0.0) + value
        self.term_batches += 1

    def _write_term_row(self, split: str) -> None:
        """Append the epoch / validation-round means of the per-batch terms to the CSV."""
        n = self.term_batches
        row = {'split': split, 'epoch': self.current_epoch, 'global_step': self.global_step, 'num_batches': n}
        for key in self.loss_log_mean_columns:
            row[key] = self.term_sums[key] / n
        write_header = not os.path.exists(self.loss_log_path)
        with open(self.loss_log_path, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=self.loss_log_columns)
            if write_header:
                writer.writeheader()
            writer.writerow(row)
        self._reset_term_stats()

    # ---- train / validate / checkpoint ----

    def _move_batch_to_device(self, batch: Dict[str, torch.Tensor]) -> None:
        for key in (
            'sparse_occupancy', 'sparse_index', 'batch_idx',
            'target_sparse_index', 'target_batch_idx',
        ):
            batch[key] = batch[key].to(self.device)

    def train_epoch(self) -> Dict:
        """Train for one epoch"""
        self._reset_term_stats()
        self.vae.train()
        epoch_losses = {'loss': 0.0, 'recon_loss': 0.0, 'kl_loss': 0.0}

        for batch in self.train_loader:
            self._move_batch_to_device(batch)

            # Forward pass
            outputs = self.vae(batch)

            # Compute loss
            loss, loss_dict = self.compute_loss(outputs, batch)

            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()

            # Gradient clipping
            if self.config.training.get('grad_clip', 0) > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.vae.parameters(),
                    self.config.training.grad_clip
                )

            self.optimizer.step()

            # Update metrics
            for key in epoch_losses:
                epoch_losses[key] += loss_dict[key]

            # Log to wandb
            if self.use_wandb and self.global_step % 10 == 0:
                wandb.log({
                    'train/loss': loss_dict['loss'],
                    'train/recon_loss': loss_dict['recon_loss'],
                    'train/skeleton_loss': loss_dict['skeleton_loss'],
                    'train/kl_loss': loss_dict['kl_loss'],
                    'train/lr': self.optimizer.param_groups[0]['lr'],
                    'global_step': self.global_step,
                })

            self.global_step += 1

        # Average losses
        num_batches = len(self.train_loader)
        for key in epoch_losses:
            epoch_losses[key] /= num_batches
        self._write_term_row('train')

        return epoch_losses

    @torch.no_grad()
    def validate(self) -> Dict:
        """Validate on validation set (BCE + KL; the skeleton term is logged, not added)"""
        self._reset_term_stats()
        self.vae.eval()
        val_losses = {'loss': 0.0, 'recon_loss': 0.0, 'kl_loss': 0.0}

        for batch in tqdm(self.val_loader, desc="Validation"):
            self._move_batch_to_device(batch)

            # Forward pass
            outputs = self.vae(batch)

            # Compute loss
            _, loss_dict = self.compute_loss(outputs, batch, include_skeleton_term=False)

            # Update metrics
            for key in val_losses:
                val_losses[key] += loss_dict[key]

        # Average losses
        num_batches = len(self.val_loader)
        for key in val_losses:
            val_losses[key] /= num_batches
        self._write_term_row('val')

        return val_losses

    def save_checkpoint(self, name: str = 'latest'):
        """Save model checkpoint"""
        checkpoint_path = os.path.join(
            self.output_dir, 'checkpoints', f'{name}.ckpt'
        )
        
        checkpoint = {
            'epoch': self.current_epoch,
            'global_step': self.global_step,
            'vae':  self.vae.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'scheduler': self.scheduler.state_dict(),
            'config': OmegaConf.to_container(self.config, resolve=True),
        }
        
        torch.save(checkpoint, checkpoint_path)
        # print(f"Saved checkpoint to {checkpoint_path}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.vae.load_state_dict(checkpoint['vae'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.scheduler.load_state_dict(checkpoint['scheduler'])
        self.current_epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        
        print(f"Loaded checkpoint from {checkpoint_path}")
    
    def train(self):
        """Main training loop"""
        print(f"Number of trainable parameters: {sum(p.numel() for p in self.vae.parameters() if p.requires_grad)}")
        best_val_loss = float('inf')
        pbar = tqdm(range(self.current_epoch, self.config.training.num_epochs))
        val_loss = None
        for epoch in pbar:
            self.current_epoch = epoch
            
            # Train
            train_losses = self.train_epoch()
            pbar.set_postfix(train_loss=train_losses['loss'], val_loss=val_loss if val_loss is not None else -1)
            
            # Validate
            if (epoch + 1) % self.config.training.val_every == 0:
                val_losses = self.validate()
                val_loss = val_losses['loss']
                
                # Log to wandb
                if self.use_wandb:
                    wandb.log({
                        'val/loss': val_losses['loss'],
                        'val/recon_loss': val_losses['recon_loss'],
                        'val/kl_loss':  val_losses['kl_loss'],
                        'epoch': epoch,
                    })
                
                # Save best model
                if val_losses['loss'] < best_val_loss:
                    best_val_loss = val_losses['loss']
                    print(f"New best model at epoch {epoch} with val loss {val_loss:.4f}")
                    self.save_checkpoint('best')
            
            # Save checkpoint
            if (epoch + 1) % self.config.training.save_every == 0:
                print(f"Saving checkpoint at epoch {epoch}")
                self.save_checkpoint(f'epoch_{epoch:04d}')
            
            self.save_checkpoint('latest')
            
            # Update learning rate
            self.scheduler.step()
        
        print("Training completed!")


def main():
    cfg = load_config()
    vae_cfg = cfg.training

    if vae_cfg.build_cache_only:
        ensure_skeleton_cache(cfg)
        return

    if vae_cfg.skeleton_weight < 0:
        raise ValueError(f"training.skeleton_weight must be >= 0, got {vae_cfg.skeleton_weight}")

    output_dir = os.path.join(PROJECT_ROOT_DIR, vae_cfg.output_dir)
    for existing in (os.path.join(output_dir, 'checkpoints', 'latest.ckpt'), os.path.join(output_dir, vae_cfg.loss_log_file)):
        if os.path.exists(existing):
            raise FileExistsError(f"{existing} already exists; choose a new training.output_dir.")

    set_reproducible_seed(cfg.training.seed)
    # Seeded RNGs, but non-deterministic kernels: deterministic mode roughly halves the step rate.
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic = False
    print(f"model.type={cfg.model.type}: output_dir={output_dir}, skeleton_weight={vae_cfg.skeleton_weight}")
    trainer = VAETrainer(
        cfg=cfg,
        output_dir=output_dir,
        use_wandb=False,
    )
    
    # Resume from checkpoint if provided
    # if args.resume is not None:
    #     trainer.load_checkpoint(args.resume)
    
    # Start training
    trainer.train()


if __name__ == '__main__':
    main()
