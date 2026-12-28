"""Connect the flow models to the project's VAE and voxel dataset.
   _load_vae : Is used for loading the configured VAE and its checkpoint.
   _grid_shapes : Is used for deriving native and bottleneck grid shapes.
   _flow_model : Is used for constructing the selected flow model.
   train : Is used for training either flow stage.
   generate : Is used for sampling and exporting decoded volumes.
"""

from importlib import import_module
from pathlib import Path

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader
from tqdm import trange

from .dataset import LatentDataset, collate_latents
from .generation import generate_sample
from .model import FeatureFlowModel, OccupancyFlowModel
from .train import FeatureFlowLoss, FlowMatchingTrainer, OccupancyFlowLoss
from .utils import (
    compute_feature_stats,
    load_flow_checkpoint,
    load_vae_checkpoint,
    logits_to_volume,
    save_volume,
)


def _load_vae(config: DictConfig):
    """Use the exact VAE class and parameters selected by the merged config."""
    checkpoint = config.generative_model.vae_checkpoint
    vae_config = config.model[config.model.type]
    module, name = vae_config.target.rsplit(".", 1)
    vae = getattr(import_module(module), name)(**vae_config.params).to(config.generative_model.device)
    load_vae_checkpoint(vae, checkpoint)
    return vae


def _grid_shapes(config: DictConfig, downsample_levels: int) -> tuple[tuple, tuple]:
    """Reverse native array axes, then apply the VAE's spatial downsampling."""
    shape_xyz = tuple(reversed(config.data.base_resolution))
    factor = 2 ** downsample_levels
    return shape_xyz, tuple(size // factor for size in shape_xyz)


def _flow_model(stage: str, generative: DictConfig, latent_channels: int):
    if stage == "occupancy":
        return OccupancyFlowModel(**generative.occupancy_model).to(generative.device)
    return FeatureFlowModel(latent_channels, **generative.feature_model).to(generative.device)


def train(stage: str, config: DictConfig) -> None:
    """Train occupancy or features independently using cached VAE posteriors."""
    from voxel_dataset import NiftiSegOccupancyDatasetSparse

    generative = config.generative_model
    torch.manual_seed(generative.seed)
    vae = _load_vae(config)
    shape_xyz, grid_shape = _grid_shapes(config, vae.downsample_levels)
    model = _flow_model(stage, generative, vae.embed_dim)
    source = NiftiSegOccupancyDatasetSparse(config, split="train", augment=False)
    # Encode every scan and its anatomy-augmented copies once; the VAE is not needed afterwards.
    dataset = LatentDataset(source, vae, shape_xyz, grid_shape, config.anatomy_augmentation)
    del source, vae

    loss = OccupancyFlowLoss()
    if stage == "features":
        loss = FeatureFlowLoss(*compute_feature_stats(dataset))
    trainer = FlowMatchingTrainer(
        model, loss, lr=generative.training.lr, max_grad_norm=generative.training.max_grad_norm
    )
    if generative.training.resume is not None:
        trainer.load(generative.training.resume)

    loader = DataLoader(
        dataset,
        batch_size=generative.training.batch_size,
        shuffle=True,
        # Main-process loading keeps posterior sampling on the Torch RNG restored on resume.
        num_workers=0,
        collate_fn=collate_latents,
    )
    output = Path(generative.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    # Keep the exact merged settings of this run beside the checkpoint.
    OmegaConf.save(config, output / f"{stage}.yaml", resolve=True)
    trainer.fit(loader, generative.training.epochs, output / f"{stage}.pt")


def generate(config: DictConfig) -> None:
    """Load both trained stages and export decoded samples with an identity affine."""
    generative = config.generative_model
    torch.manual_seed(generative.seed)
    vae = _load_vae(config)
    shape_xyz, grid_shape = _grid_shapes(config, vae.downsample_levels)
    occupancy_model = _flow_model("occupancy", generative, vae.embed_dim)
    feature_model = _flow_model("features", generative, vae.embed_dim)
    load_flow_checkpoint(occupancy_model, generative.generation.occupancy_checkpoint)
    statistics = load_flow_checkpoint(feature_model, generative.generation.feature_checkpoint)
    generator = torch.Generator(device=generative.device).manual_seed(generative.seed)

    output = Path(generative.generation.output_dir)
    # Match the dense baseline's sample frame without requiring a source scan.
    affine = np.eye(4, dtype=np.float32)
    for index in trange(generative.generation.num_samples, desc="Generating"):
        logits = generate_sample(
            occupancy_model, feature_model, vae, grid_shape,
            statistics["mean"], statistics["std"],
            occupancy_steps=generative.generation.occupancy_steps,
            feature_steps=generative.generation.feature_steps,
            occupancy_threshold=generative.generation.occupancy_threshold,
            generator=generator,
        )
        volume = logits_to_volume(logits, shape_xyz, generative.generation.decoder_threshold)
        save_volume(volume, output / f"sample_{index:04d}.nii.gz", affine)
