from __future__ import annotations

import os
from pathlib import Path

os.environ["SPARSE_ATTN_BACKEND"] = "xformers"

import numpy as np
import torch
from omegaconf import OmegaConf
from tqdm import tqdm

from direct3d_s2.utils import instantiate_from_config
from environment_setup import load_config
from metrics.segmentation import betti_errors, cldice_score, dice_score
from dense_conv_baseline.trainer import DenseVAETrainer
from inference_vae_ours import _sparse_logits_to_dense_xyz

from ablations.spectral_nature.costa_crop_dataset import CostaCropDenseDataset, CostaCropSparseDataset


def load_sparse_vae(checkpoint_path: str, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    cfg = OmegaConf.create(checkpoint["config"])
    if cfg.model.type == "sparse_vae_384":
        vae = instantiate_from_config(cfg.model.sparse_vae_384).to(device)
    elif cfg.model.type == "sparse_vae_no_transformer_384":
        vae = instantiate_from_config(cfg.model.sparse_vae_no_transformer_384).to(device)
    else:
        raise ValueError(f"Unknown sparse COSTA VAE type: {cfg.model.type}")
    vae.load_state_dict(checkpoint["vae"], strict=True)
    vae.decoder.chunk_size = 1
    vae.eval()
    return vae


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
    vae = load_sparse_vae(cfg.ablation.costa_sparse_checkpoint, device)
    output_dir = Path(cfg.ablation.costa_sparse_inference_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    crop_resolution = tuple(int(v) for v in cfg.ablation.costa_crop_resolution)
    threshold = float(cfg.ablation.costa_inference_threshold)

    dice_scores = []
    cldice_scores = []
    betti0_errors = []
    betti1_errors = []
    for sparse_sample, dense_sample in tqdm(zip(sparse_dataset, dense_dataset), total=len(sparse_dataset), desc="Sparse test inference"):
        coords = sparse_sample["coords"].to(device)
        occ = sparse_sample["sparse_occupancy"].to(device)
        batch = {
            "sparse_occupancy": occ.squeeze(-1),
            "sparse_index": coords,
            "batch_idx": torch.zeros(coords.shape[0], dtype=torch.long, device=device),
        }
        latent, _ = vae.encode(batch, sample_posterior=False)
        reconst_x = vae.decoder(latent, return_feat=False)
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
        DenseVAETrainer._save_nifti_xyz(pred_xyz, str(output_dir / f"{safe_name}_pred.nii.gz"))
        DenseVAETrainer._save_nifti_xyz(gt_xyz, str(output_dir / f"{safe_name}_gt.nii.gz"))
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


def main() -> None:
    cfg = load_config()
    run_inference(cfg)


if __name__ == "__main__":
    main()
