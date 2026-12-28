from __future__ import annotations

from typing import Optional

import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from environment_setup import load_config
from voxel_dataset import ensure_skeleton_cache
from .dataset_npy_cache import NpyCacheDenseVoxelDataset
from .trainer import DenseVAETrainer, dense_collate_fn


def set_single_torch_thread(_worker_id: int) -> None:
    torch.set_num_threads(1)


class NpyCacheDenseVAETrainer(DenseVAETrainer):
    """
    DenseVAETrainer whose training crops come from the .npy cache in dense_vae_training.npy_cache_dir.
    The validation loader is the parent's (full NIfTI volumes).
    """

    def __init__(
        self,
        output_dir: str = "outputs/dense_vae_training",
        use_wandb: bool = False,
        use_amp: bool = False,
        resume_from: Optional[str] = None,
        config: Optional[OmegaConf] = None,
    ) -> None:
        config = load_config() if config is None else config
        if config.dense_vae_training.get("npy_cache_dir", None) is None:
            raise ValueError(
                "dense_vae_training.npy_cache_dir is not set; add it to the config or pass "
                "dense_vae_training.npy_cache_dir=<dir> on the command line."
            )
        super().__init__(
            output_dir=output_dir,
            use_wandb=use_wandb,
            use_amp=use_amp,
            resume_from=resume_from,
            config=config,
        )

    def _build_dataloader(self, split: str) -> DataLoader:
        if split != "train":
            return super()._build_dataloader(split)
        skeleton_coords = None
        if self.skeleton_weight > 0:
            skeleton_coords = ensure_skeleton_cache(self.config, splits=("train",))["train"]
        dataset = NpyCacheDenseVoxelDataset(
            npy_cache_dir=str(self.config.dense_vae_training.npy_cache_dir),
            cfg=self.config,
            split="train",
            augment=True,
            crop_size=self.config.dense_vae_training.get("crop_size", 128),
            min_fg_fraction=self.config.dense_vae_training.get("min_fg_fraction", 0.005),
            skeleton_coords=skeleton_coords,
        )
        return DataLoader(
            dataset,
            batch_size=int(self.config.dense_vae_training.batch_size),
            shuffle=True,
            num_workers=int(self.config.dense_vae_training.num_workers),
            collate_fn=dense_collate_fn,
            pin_memory=True,
            persistent_workers=bool(self.config.dense_vae_training.num_workers),
            prefetch_factor=int(self.config.dense_vae_training.get("prefetch_factor", 2)),
            worker_init_fn=set_single_torch_thread,
        )


if __name__ == "__main__":
    cfg = load_config()
    trainer = NpyCacheDenseVAETrainer(
        output_dir=cfg.dense_vae_training.output_dir,
        use_wandb=False,
        use_amp=False,
        config=cfg,
    )
    trainer.train()
