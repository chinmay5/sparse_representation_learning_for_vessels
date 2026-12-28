import os
import numpy as np
import torch
from tqdm import tqdm
import nibabel as nib

from generative_model.anatomy_augmentation import augment_copy
from dense_conv_baseline.dataset import DenseVoxelDataset
from dense_conv_baseline.inference_vae_dense import DenseVAEWrapper
from environment_setup import load_config

FEATURE_SUBDIR = "encoder_feats"  # in dense_vae_training.output_dir


def latent_filenames(scan_filename, copies):
    """Names of the files compute_features writes for one scan: {basename}.pt, then {basename}_aug{k}.pt for k = 1..copies."""
    basename = os.path.basename(scan_filename)
    return [basename.replace(".nii.gz", ".pt")] + [
        basename.replace(".nii.gz", f"_aug{copy_index}.pt") for copy_index in range(1, copies + 1)
    ]


# -----------------------------
# Feature extraction
# -----------------------------

def _encode_posterior(vae, vae_wrapper, volume, device):
    """Dense VAE posterior {"mean", "var"} of one (1, X, Y, Z) occupancy volume, encoded on `device`; returned as float32 CPU tensors."""
    dense_input = (
        volume
        .unsqueeze(0)
        .to(device=device, dtype=vae_wrapper.vae_dtype)
        .contiguous(memory_format=torch.channels_last_3d)
    )
    
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16): 
        h = vae(dense_input)
        z_mu = vae_wrapper.vae.quant_conv_mu(h)
        z_log_var = vae_wrapper.vae.quant_conv_log_sigma(h)
        z_log_var = torch.clamp(z_log_var, -30.0, 20.0)
        z_sigma = torch.exp(z_log_var / 2)
        z_var = z_sigma.pow(2)
    return {
        "mean": z_mu.detach().cpu().float(),
        "var": z_var.detach().cpu().float(),
    }


@torch.inference_mode()
def compute_features(
    cfg,
    checkpoint_path,
    dataset,
    outdir=None,
):
    """Save the posterior of every scan as {basename}.pt and of its augmented copies as {basename}_aug{k}.pt in `outdir`
    (default: FEATURE_SUBDIR of dense_vae_training.output_dir).

    The copies come from generative_model.anatomy_augmentation.augment_copy with the project's
    anatomy_augmentation block, so they match the sparse pipeline's copies.
    """
    if outdir is None:
        outdir = os.path.join(cfg.dense_vae_training.output_dir, FEATURE_SUBDIR)
    os.makedirs(outdir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vae_wrapper = DenseVAEWrapper(checkpoint_path=checkpoint_path, device=device)
    vae = torch.compile(vae_wrapper.vae.encoder)
    print(vae)
    augmentation = cfg.anatomy_augmentation

    for idx in tqdm(range(len(dataset)), desc="Extracting Encoder features"):
        # Load the dense occupancy from the original NIfTI file
        sample = dataset[idx]
        volume = sample["dense_occupancy"]
        filename = os.path.basename(sample["filename"])
        output_names = latent_filenames(filename, augmentation.copies)
        # Save each latent right away: keeping all of them in memory would need ~50 GB.
        feature_file = os.path.join(outdir, output_names[0])
        torch.save(_encode_posterior(vae, vae_wrapper, volume, device), feature_file)

        coords = torch.nonzero(volume[0]).to(device)
        for copy_index in range(1, augmentation.copies + 1):
            augmented_coords = augment_copy(coords, volume.shape[1:], filename, copy_index, augmentation).cpu()
            augmented = torch.zeros_like(volume)
            augmented[0, augmented_coords[:, 0], augmented_coords[:, 1], augmented_coords[:, 2]] = 1.0
            feature_file = os.path.join(outdir, output_names[copy_index])
            torch.save(_encode_posterior(vae, vae_wrapper, augmented, device), feature_file)
        torch.cuda.empty_cache()
    print(f"Saved extracted features and labels to output directory: {outdir}")

if __name__ == "__main__":
    cfg = load_config()
    dataset = DenseVoxelDataset(
            cfg=cfg,
            split="train",
            augment=False,
            crop_size=None,
            min_fg_fraction=0.0,
        )
    
    compute_features(
        cfg=cfg,
        checkpoint_path=os.path.join(cfg.dense_vae_training.output_dir, "checkpoints", "best.ckpt"),
        dataset=dataset,
    )
