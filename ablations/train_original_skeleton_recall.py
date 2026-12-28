"""
Loss ablation: the sparse VAE trained with the original Skeleton Recall loss (Kirchhoff et al., ECCV 2024).

    L = mean_{v in decoded} BCE(logit(v), 1[v in GT])
      + skeleton_weight * (1 - mean_b SoftSkeletonRecall_b)
      + vae_weight * KL

The BCE and KL terms are those of train_vae.skeleton_recall_loss_terms. The bare-skeleton BCE of the default
VAE is replaced by the soft skeleton recall on the tubed skeleton of the official SkeletonTransform
(skeleton_recall/training/data_augmentation/skeletonization.py):

    tube = dilation(skeletonize(GT), L1 diamond of radius 2) AND GT

The skeleton is the one of the default VAE (voxel_dataset.ensure_skeleton_cache); the tube is built from it and
cached next to the other caches (TUBE_CACHE_NAME in data.processed_dir_isotropic_cropped_cache).

Soft skeleton recall (official SoftSkeletonRecallLoss, batch_dice=False, smooth=1e-5), per volume b of the batch:

    p        = sigmoid(logit) in fp32 on the decoded voxels
    inter_b  = sum of p over the decoded voxels of tube_b
    sum_gt_b = |tube_b| over the region the decoder covers (also the tube voxels without a decoded voxel:
               p = 0 there, no gradient)
    rec_b    = (inter_b + smooth) / (sum_gt_b + smooth)

The region the decoder covers differs between the modes. In training the decoder decodes ONE random cube per
batch (SparseSDFDecoder.forward_single_chunk, the same box for all volumes of the batch), so |tube_b| counts the
tube voxels of volume b inside that cube; a volume without tube voxels in the cube gets rec_b = 1 and stays in the
batch mean. In validation the decoder decodes the full volume, so |tube_b| is the full tube. The cube is read from
the decoder (ChunkBoundsDecoder, see below), which stores the bounds of its latest training forward pass.

The official loss returns -mean_b(rec_b); this script uses 1 - mean_b(rec_b) (same gradient, in [0, 1]), which is
also what loss_skeleton in loss_terms.csv holds. Validation (best.ckpt) uses BCE + KL only (VAETrainer).

Settings: the project config (block `training`) with OmegaConf dotlist overrides; training.skeleton_weight is the
weight of the recall term, training.build_cache_only=true builds the tube cache and exits. The run of the paper uses
training.batch_size=8. Evaluate the checkpoint with inference_vae_ours.py, like the default VAE.
Usage (from the repo root):
    python -m ablations.train_original_skeleton_recall \
        training.output_dir=outputs/vae_original_skeleton_recall training.batch_size=8
"""

import os
os.environ['SPARSE_ATTN_BACKEND'] = 'xformers'
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import tqdm
from omegaconf import OmegaConf
from scipy.ndimage import generate_binary_structure, iterate_structure
from skimage.morphology import dilation
from torch.utils.data import Dataset

from direct3d_s2.models.autoencoders.decoder import SparseOccupancyDecoder
from direct3d_s2.models.autoencoders.ss_vae import SparseOccupancyVAE
from direct3d_s2.utils.util import set_reproducible_seed
from environment_setup import PROJECT_ROOT_DIR, load_config
from train_vae import VAETrainer, coords_in, skeleton_recall_loss_terms
from voxel_dataset import (
    SkeletonOccupancyDatasetSparse, ensure_skeleton_cache, load_gt_occupancy, load_pickle, save_pickle,
)

TUBE_CACHE_NAME = 'original_skeleton_recall_tube_cache_v1.pkl'
TUBE_CACHE_SPLITS = ('train', 'val')
TUBE_CACHE_NUM_WORKERS = min(8, os.cpu_count() or 1)
TUBE_DILATION_RADIUS = 2  # L1 radius of the diamond footprint
TUBE_BBOX_PAD = 2  # background margin around the GT bbox for the dilation (the tube is masked by GT)
SMOOTH = 1e-5


def tube_footprint() -> np.ndarray:
    """L1 diamond of radius TUBE_DILATION_RADIUS (3D, 6-connectivity structure iterated)."""
    return iterate_structure(generate_binary_structure(3, 1), TUBE_DILATION_RADIUS)


def tube_from_skeleton(gt: np.ndarray, skeleton_coords: np.ndarray, pad: int = TUBE_BBOX_PAD) -> np.ndarray:
    """
    (T,3) int16 coords of dilation(skeleton, diamond) AND gt, in the frame of `gt` (bool volume).
    The dilation runs on the GT bounding box padded by `pad` voxels, then the coords are shifted back.
    """
    gt_index = np.argwhere(gt)
    lo = np.maximum(gt_index.min(axis=0) - pad, 0)
    hi = np.minimum(gt_index.max(axis=0) + 1 + pad, gt.shape)
    gt_crop = gt[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    skeleton_crop = np.zeros_like(gt_crop)
    shifted = skeleton_coords.astype(np.int64) - lo
    skeleton_crop[shifted[:, 0], shifted[:, 1], shifted[:, 2]] = True
    tube_crop = dilation(skeleton_crop, footprint=tube_footprint()) & gt_crop
    return (np.argwhere(tube_crop) + lo).astype(np.int16)


def _build_tube_item(filename: str, skeleton_coords: np.ndarray, processed_dir: str) -> Tuple[str, np.ndarray]:
    gt = load_gt_occupancy(filename, processed_dir)
    return filename, tube_from_skeleton(gt, skeleton_coords)


def tube_cache_path(cfg) -> str:
    return os.path.join(cfg.data.processed_dir_isotropic_cropped_cache, TUBE_CACHE_NAME)


def tube_cache_meta(cfg) -> Dict:
    return {
        'skeleton_cache': str(cfg.training.cache_file),
        'processed_dir': str(cfg.data.processed_dir_isotropic_cropped),
        'dilation': f'skimage.morphology.dilation, L1 diamond radius {TUBE_DILATION_RADIUS}, AND GT',
    }


def ensure_tube_cache(cfg) -> Dict[str, Dict[str, np.ndarray]]:
    """
    Load {split: {filename: (T,3) int16}} from tube_cache_path(cfg), or build it (in parallel) from the bare-skeleton cache
    and the GT volumes of the train and val splits and save it. An existing file with other meta fails.
    """
    meta = tube_cache_meta(cfg)
    cache_path = tube_cache_path(cfg)
    if os.path.exists(cache_path):
        cached = load_pickle(cache_path)
        if cached['meta'] != meta:
            raise RuntimeError(f"{cache_path} has meta {cached['meta']}, expected {meta}.")
        return cached['data']

    skeletons = ensure_skeleton_cache(cfg, splits=TUBE_CACHE_SPLITS)
    build_item = partial(_build_tube_item, processed_dir=cfg.data.processed_dir_isotropic_cropped)
    data = {}
    for split in TUBE_CACHE_SPLITS:
        filenames = list(skeletons[split].keys())
        coords = [skeletons[split][f] for f in filenames]
        print(f"[{split}] building tubed skeleton for {len(filenames)} volumes ({TUBE_CACHE_NUM_WORKERS} workers)...")
        start = time.time()
        with ProcessPoolExecutor(max_workers=TUBE_CACHE_NUM_WORKERS) as executor:
            items = executor.map(build_item, filenames, coords)
            data[split] = {f: tube for f, tube in tqdm.tqdm(items, total=len(filenames), desc=split)}
        print(f"[{split}] tube build took {time.time() - start:.0f}s")
    tmp_path = f"{cache_path}.tmp"
    save_pickle({'meta': meta, 'data': data}, tmp_path)
    os.replace(tmp_path, cache_path)
    print(f"Saved tubed skeleton cache to {cache_path}")
    return data


def soft_skeleton_recall_loss(
    logits: torch.Tensor,
    pred_coords: torch.Tensor,
    tube_coords: torch.Tensor,
    num_volumes: int,
    smooth: float = SMOOTH,
) -> torch.Tensor:
    """
    1 - mean_b rec_b with rec_b = (sum_{v in decoded & tube_b} sigmoid(logit_v) + smooth) / (|tube_b| + smooth).

    logits: (N,) decoded voxels; pred_coords: (N,4) (batch index, x, y, z); tube_coords: (M,4) the tube voxels of
    the batch that the decoder covers, decoded or not (an undecoded tube voxel adds to |tube_b| only).
    num_volumes: volumes in the batch.
    """
    probs = torch.sigmoid(logits.float())
    is_tube = coords_in(pred_coords, tube_coords)
    inter = torch.zeros(num_volumes, dtype=probs.dtype, device=probs.device)
    inter = inter.index_add(0, pred_coords[is_tube, 0], probs[is_tube])
    sum_gt = torch.bincount(tube_coords[:, 0], minlength=num_volumes).to(probs.dtype)
    recall = (inter + smooth) / (sum_gt + smooth)
    return 1.0 - recall.mean()


def tube_in_cube(tube_coords: torch.Tensor, cube: Tuple[int, int, int, int, int, int]) -> torch.Tensor:
    """
    The rows of tube_coords (M,4: batch index, x, y, z) inside cube = (x0, x1, y0, y1, z0, z1), ends exclusive,
    in the fine-grid coordinates of the tube.
    """
    x0, x1, y0, y1, z0, z1 = cube
    inside = (
        (tube_coords[:, 1] >= x0) & (tube_coords[:, 1] < x1)
        & (tube_coords[:, 2] >= y0) & (tube_coords[:, 2] < y1)
        & (tube_coords[:, 3] >= z0) & (tube_coords[:, 3] < z1)
    )
    return tube_coords[inside]


class ChunkBoundsDecoder(SparseOccupancyDecoder):
    """
    SparseOccupancyDecoder that keeps the cube of its latest training forward pass.
    Training forward -> forward_single_chunk -> split_single_chunk draws the cube; this subclass stores
    bounds['original'] (x0, x1, y0, y1, z0, z1; exclusive ends, fine-grid coordinates of the decoded coords) in
    last_train_chunk_bounds. take_train_chunk_bounds() returns it and clears it, so a loss can only use the cube
    of the forward pass it belongs to.
    """

    def __init__(self, **decoder_params):
        super().__init__(**decoder_params)
        self.last_train_chunk_bounds: Optional[Tuple[int, int, int, int, int, int]] = None

    def split_single_chunk(self, x, chunk_size=4, padding=4):
        bounds = super().split_single_chunk(x, chunk_size=chunk_size, padding=padding)
        self.last_train_chunk_bounds = bounds['original']
        return bounds

    def take_train_chunk_bounds(self) -> Tuple[int, int, int, int, int, int]:
        """Return the cube of the latest training forward pass and clear it; fail if there is none."""
        if self.last_train_chunk_bounds is None:
            raise RuntimeError("No training chunk bounds: the decoder did not run a training forward pass "
                               "(or the bounds were already taken).")
        bounds = self.last_train_chunk_bounds
        self.last_train_chunk_bounds = None
        return bounds


class ChunkBoundsOccupancyVAE(SparseOccupancyVAE):
    """
    SparseOccupancyVAE with a ChunkBoundsDecoder as decoder. The decoder is built with the same arguments as the
    one of SparseOccupancyVAE (the same config keys), so the architecture and the state dict keys are unchanged.
    """

    def __init__(self, **vae_params):
        super().__init__(**vae_params)
        self.decoder = ChunkBoundsDecoder(
            resolution=vae_params['resolution'],
            model_channels=vae_params['model_channels_decoder'],
            latent_channels=vae_params['embed_dim'],
            num_blocks=vae_params['num_blocks_decoder'],
            num_heads=vae_params['num_heads_decoder'],
            num_head_channels=vae_params['num_head_channels_decoder'],
            out_channels=vae_params['out_channels'],
            use_fp16=vae_params['use_fp16'],
            use_checkpoint=vae_params['use_checkpoint'],
            chunk_size=vae_params['chunk_size'],
            downsample_levels=vae_params['downsample_levels'],
        )


class OriginalSkeletonRecallTrainer(VAETrainer):
    """VAETrainer whose skeleton term is the soft skeleton recall on the tubed skeleton."""

    def _build_vae(self):
        """ChunkBoundsOccupancyVAE with the parameters of config model.sparse_vae_384 (the only supported type)."""
        if self.config.model.type != 'sparse_vae_384':
            raise ValueError(f"model.type must be sparse_vae_384, got {self.config.model.type}")
        vae_params = OmegaConf.to_container(self.config.model.sparse_vae_384.params, resolve=True)
        return ChunkBoundsOccupancyVAE(**vae_params)

    def _build_dataset(self, split: str) -> Dataset:
        """Dataset of a split with the tubed skeleton as `skeleton_coords` (same flips / rot90 as the occupancy)."""
        return SkeletonOccupancyDatasetSparse(
            cfg=self.config,
            split=split,
            augment=(split == 'train'),
            skeleton_coords=ensure_tube_cache(self.config)[split],
            max_files=self.config.training.debug_max_files,
        )

    def compute_loss_tensors(self, outputs, batch):
        """
        skeleton_recall_loss_terms with 'skeleton_loss' replaced by the soft skeleton recall term.
        Training (self.vae.training): the tube is restricted to the cube the decoder decoded in this forward pass.
        Validation: the decoder covers the full volume, so the full tube is used.
        """
        terms = skeleton_recall_loss_terms(outputs, batch)
        logits = outputs['reconst_x'].feats.squeeze(-1)
        tube_coords = torch.cat(
            [batch['skeleton_batch_idx'].unsqueeze(-1), batch['skeleton_sparse_index']], dim=-1
        ).to(device=logits.device, dtype=torch.int64)
        decoder = self.vae.decoder
        if self.vae.training:
            tube_coords = tube_in_cube(tube_coords, decoder.take_train_chunk_bounds())
        elif decoder.last_train_chunk_bounds is not None:
            raise RuntimeError("Validation forward pass with unread training chunk bounds.")
        terms['skeleton_loss'] = soft_skeleton_recall_loss(
            logits, terms['pred_coords'], tube_coords, num_volumes=len(batch['filename']))
        return terms


def main():
    cfg = load_config()
    vae_cfg = cfg.training

    if vae_cfg.build_cache_only:
        ensure_tube_cache(cfg)
        return

    if vae_cfg.skeleton_weight < 0:
        raise ValueError(f"training.skeleton_weight must be >= 0, got {vae_cfg.skeleton_weight}")

    output_dir = os.path.join(PROJECT_ROOT_DIR, vae_cfg.output_dir)
    for existing in (os.path.join(output_dir, 'checkpoints', 'latest.ckpt'), os.path.join(output_dir, vae_cfg.loss_log_file)):
        if os.path.exists(existing):
            raise FileExistsError(f"{existing} already exists; choose a new training.output_dir.")

    set_reproducible_seed(cfg.training.seed)
    # Seeded RNGs, but non-deterministic kernels (as train_vae.py).
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic = False
    print(f"model.type={cfg.model.type}: output_dir={output_dir}, skeleton_weight={vae_cfg.skeleton_weight} (soft skeleton recall)")
    trainer = OriginalSkeletonRecallTrainer(cfg=cfg, output_dir=output_dir, use_wandb=False)
    trainer.train()


if __name__ == '__main__':
    main()
