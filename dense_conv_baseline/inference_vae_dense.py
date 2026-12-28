from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import nibabel as nib
import torch
from .trainer import model_params

from environment_setup import load_config
from .dataset import DenseVoxelDataset
from metrics.segmentation import cldice_score, dice_score
from monai.apps.generation.maisi.networks.autoencoderkl_maisi import AutoencoderKlMaisi

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
import torch._dynamo
torch._dynamo.config.suppress_errors = True


class DenseVAELoader:
    @staticmethod
    def load_vae_from_checkpoint(checkpoint_path: str, device: str = "cuda"):
        print(f"Loading Dense VAE from {checkpoint_path}...")
        checkpoint = torch.load(checkpoint_path, map_location="cpu")

        model_params["use_checkpointing"] = True
        model_params["norm_float16"] = True
        model_params['num_splits'] = 8 
        amp_dtype = torch.float16 if device == "cuda" else torch.float32
        vae = AutoencoderKlMaisi(**model_params).to(device=device, dtype=amp_dtype)
        vae = vae.to(memory_format=torch.channels_last_3d)
        try:
            vae = torch.compile(vae)
        except Exception as exc:
            print(f"Warning: torch.compile failed for MAISI VAE ({exc}), continuing without compile.")

        vae.load_state_dict(checkpoint["vae"], strict=True)
        #vae = vae.to(memory_format=torch.channels_last_3d)
        vae.eval()
        print(vae)
        #vae = torch.compile(vae)
        checkpoint_info = {
            "epoch": checkpoint.get("epoch"),
            "global_step": checkpoint.get("global_step"),
        }
        print(f"✓ Loaded Dense VAE (epoch {checkpoint_info['epoch']}, step {checkpoint_info['global_step']})")
        return vae, checkpoint_info


class DenseVAEWrapper:
    def __init__(self, checkpoint_path: str, device: str = "cuda"):
        self.vae, _ = DenseVAELoader.load_vae_from_checkpoint(checkpoint_path, device=device)
        self.device = device
        self.vae_dtype = next(self.vae.parameters()).dtype

@torch.inference_mode()
def run_test_split_inference(
    checkpoint_path: str,
    device: str = "cuda",
    threshold: float = 0.5,
    output_dir: str = "outputs/dense_vae_reconstructions",
):
    cfg = load_config()
    dataset = DenseVoxelDataset(
        cfg=cfg,
        split="test",
        normalize=True,
        augment=False,
    )

    vae_wrapper = DenseVAEWrapper(checkpoint_path=checkpoint_path, device=device)

    dice_scores = []
    cldice_scores = []
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    latent_dir = output_dir / "latents"
    latent_dir.mkdir(parents=True, exist_ok=True)

    for idx in range(len(dataset)):
        sample = dataset[idx]
        filename = sample["filename"]
        gt_dense = sample["dense_occupancy"].numpy().astype(np.uint8)

        # Create a simple crop
        # crop_size = 96
        # half_crop = crop_size // 2
        # center = np.array(gt_dense.shape[1:]) // 2
        # start = center - half_crop
        # end = center + half_crop

        # Ensure bounds are within the original volume
        # start = np.maximum(start, 0)
        # end = np.minimum(end, np.array(gt_dense.shape[1:]))

        # Crop the ground truth and input data
        # print(gt_dense.shape)
        # gt_dense = gt_dense[:, start[0]:end[0], start[1]:end[1], start[2]:end[2]]
        # print(gt_dense.shape)
        sample["dense_occupancy"] = torch.as_tensor(gt_dense, dtype=torch.float32) 

        dense_input = (
            sample["dense_occupancy"]
            .unsqueeze(0)
            .to(device=device, dtype=vae_wrapper.vae_dtype)
            .contiguous(memory_format=torch.channels_last_3d)
        )
        with torch.no_grad(), torch.autocast(device_type=device, dtype=vae_wrapper.vae_dtype):
            z_mu, z_sigma = vae_wrapper.vae.encode(dense_input)
            z = vae_wrapper.vae.sampling(z_mu, z_sigma)
            reconst_x = vae_wrapper.vae.decode(z) 
            logits = reconst_x.squeeze(0)
        probs = torch.sigmoid(logits)
        pred_dense = (probs >= threshold).cpu().numpy().astype(np.uint8)

        # Remove channel dimension for metrics
        gt_dense_xyz = gt_dense.squeeze(0)
        pred_dense_xyz = pred_dense.squeeze(0)

        dice = dice_score(pred_dense_xyz, gt_dense_xyz)
        cldice = cldice_score(pred_dense_xyz, gt_dense_xyz)
        dice_scores.append(dice)
        cldice_scores.append(cldice)

        safe_name = Path(os.path.basename(filename)).name.replace(".nii.gz", "").replace(".nii", "")
        latent_encoding = z.squeeze(0).detach().cpu()
        latent_path = latent_dir / f"{safe_name}.pt"
        torch.save(latent_encoding, latent_path)

        pred_zyx = pred_dense_xyz.transpose(2, 1, 0)
        gt_zyx = gt_dense_xyz.transpose(2, 1, 0)
        affine = np.eye(4, dtype=np.float32)
        nib.save(nib.Nifti1Image(pred_zyx.astype(np.uint8), affine), output_dir / f"{safe_name}_pred.nii.gz")
        nib.save(nib.Nifti1Image(gt_zyx.astype(np.uint8), affine), output_dir / f"{safe_name}_gt.nii.gz")

        print(f"{filename} | DICE: {dice:.3f} | clDICE: {cldice:.3f}")

    if dice_scores:
        mean_dice = float(np.mean(dice_scores))
        mean_cldice = float(np.mean(cldice_scores))
        print(f"Mean | DICE: {mean_dice:.3f} | clDICE: {mean_cldice:.3f}")


if __name__ == "__main__":
    cfg = load_config()
    output_dir = cfg.dense_vae_training.output_dir
    run_test_split_inference(
        checkpoint_path=os.path.join(output_dir, "checkpoints", "best.ckpt"),
        device="cuda",
        threshold=0.5,
        output_dir=os.path.join(output_dir, "inference_results")
    )
