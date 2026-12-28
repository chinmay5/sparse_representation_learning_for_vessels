from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
from monai.apps.generation.maisi.networks.autoencoderkl_maisi import AutoencoderKlMaisi
from tqdm import tqdm

from environment_setup import load_config
from metrics.segmentation import betti_errors, cldice_score, dice_score
from dense_conv_baseline.trainer import DenseVAETrainer
from dense_conv_baseline.trainer import model_params

from ablations.spectral_nature.costa_crop_dataset import CostaCropDenseDataset


def load_dense_vae(checkpoint_path: str, device: torch.device) -> AutoencoderKlMaisi:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    params = dict(checkpoint.get("model_params", model_params))
    vae = AutoencoderKlMaisi(**params).to(device)
    vae.load_state_dict(checkpoint["vae"], strict=True)
    vae.eval()
    return vae


@torch.inference_mode()
def run_inference(cfg) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = CostaCropDenseDataset(
        split="test",
        data_dir=cfg.ablation.costa_crop_loc,
        seed=cfg.dense_vae_training.seed,
        augment=False,
    )
    vae = load_dense_vae(cfg.ablation.costa_dense_checkpoint, device)
    output_dir = Path(cfg.ablation.costa_dense_inference_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    threshold = float(cfg.ablation.costa_inference_threshold)

    dice_scores = []
    cldice_scores = []
    betti0_errors = []
    betti1_errors = []
    for sample in tqdm(dataset, desc="Dense test inference"):
        gt_xyz = sample["dense_occupancy"].squeeze(0).numpy().astype(np.uint8)
        dense = sample["dense_occupancy"].unsqueeze(0).to(device)
        z_mu, z_sigma = vae.encode(dense)
        z = vae.sampling(z_mu, z_sigma)
        logits = vae.decode(z).squeeze(0).squeeze(0)
        pred_xyz = (torch.sigmoid(logits) >= threshold).cpu().numpy().astype(np.uint8)

        dice = dice_score(pred_xyz, gt_xyz)
        cldice = cldice_score(pred_xyz, gt_xyz)
        betti0_error, betti1_error = betti_errors(pred_xyz, gt_xyz)
        dice_scores.append(dice)
        cldice_scores.append(cldice)
        betti0_errors.append(betti0_error)
        betti1_errors.append(betti1_error)

        safe_name = Path(os.path.basename(sample["filename"])).name.replace(".nii.gz", "").replace(".nii", "")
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
