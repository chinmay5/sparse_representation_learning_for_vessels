"""
MedVAE reconstruction baseline: encodes and decodes the test split with the pretrained medvae_4_1_3d (CT) model and saves the
thresholded reconstructions (<case>_pred.nii.gz) to medvae_reconstruction_dir of the project config.

Run from the repository root (needs the medvae package):
    CUDA_VISIBLE_DEVICES=0 python -m medVAE_baselines.benchmark_vae_recon
"""

import os
from pathlib import Path
os.environ["TORCH_CUDA_FUSER_ENABLE"]="1"  # Enable torch.compile
os.environ["CUDNN_BENCHMARK"]="1"  # Enable cuDNN benchmark
import numpy as np
import math
import matplotlib.pyplot as plt

# import pandas as pd
from tqdm import tqdm
import os
import torch
from torch.utils.data import DataLoader
from environment_setup import PROJECT_ROOT_DIR, load_config

import torch._dynamo
torch._dynamo.config.suppress_errors = True
import nibabel as nib
import argparse
from monai.inferers import sliding_window_inference

# check if cuda available
print(f"CUDA available: {torch.cuda.is_available()}")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def _normalize_pix(pix):
    p = list(pix); return np.asarray(p + [p[-1]] * (3 - len(p)), float)

def _center_copy(src, dst):
    s = np.array(src.shape, int); d = np.array(dst.shape, int)
    l = np.minimum(s, d)
    ss0 = np.clip((s - d) // 2, 0, None); ds0 = np.clip((d - s) // 2, 0, None)
    src_sl = tuple(slice(int(a), int(a + b)) for a, b in zip(ss0, l))
    dst_sl = tuple(slice(int(a), int(a + b)) for a, b in zip(ds0, l))
    dst[dst_sl] = src[src_sl]
    return dst

def _center_fit(arr, target_shape):
    print(f'Center fitting from {arr.shape} to {target_shape}')
    return _center_copy(arr, np.zeros(tuple(map(int, target_shape)), dtype=arr.dtype))

def _fourier_resize(x, newshape):
    X = np.fft.fftshift(np.fft.fftn(x))
    Y = _center_fit(X, newshape)
    return np.fft.ifftn(np.fft.ifftshift(Y)).real

def resample(curnt_pix, targt_pix, arr, targt_dim, sf=False, fobj=None):
    cps, tps = _normalize_pix(curnt_pix), _normalize_pix(targt_pix)
    print(f'Current pix: {cps}, Target pix: {tps}')
    tdim = tuple(map(int, (arr.shape if targt_dim is None else targt_dim)))
    if fobj is not None:
        fobj.write(f"pixel size [current, target]: {cps.tolist()} {tps.tolist()}\n")
    if np.allclose(cps, tps, atol=1e-3):
        out = arr
    else:
        newshape = tuple(np.maximum(1, np.rint(np.array(arr.shape) * (cps / tps))).astype(int))
        out = _fourier_resize(arr, newshape)
        print(f'Resampled shape from {arr.shape} to {out.shape}')
    if out.shape != tdim:
        out = _center_fit(out, tdim)
    return np.fft.fftshift(np.fft.fftn(out)) if sf else out

# def preprocess_emd(data, spacing=[0.5,0.5,0.5], cent=[128,128,128], core_dims=[256,256,256]):
    target_shape = torch.tensor([384, 384, 384])
    target_spacing = np.array([1.0,1.0,1.0])

    # padd by 1 if shape is odd
    data = np.pad(data, [(0, s & 1) for s in data.shape], mode='edge')

    # resample to target spacing from current spacing using pytorch gpu
    orig_shape = data.shape
    uc = [spacing[0]*orig_shape[0], spacing[1]*orig_shape[1], spacing[2]*orig_shape[2], 90, 90, 90]  # z, y, x order

    # apply lowpass filter
    _, lowpassed = ideal_filter(uc=uc, arr=data, resol=1.0)
    print(f'Lowpassed shape{lowpassed.shape}')

    # resample to target spacing
    # resampled = resample_data(spacing, target_spacing, lowpassed, targt_dim=target_shape)
    resampled = resample(spacing, target_spacing, lowpassed, targt_dim=target_shape)
    # print(f'Resampled shape{resampled.shape}')

    # clip to 0-99 percentile
    lower = np.min(resampled) # torch.quantile(padded, 0.01)
    upper = np.quantile(resampled, 0.9999)

    # clamp and normalize
    normalized = np.clip(resampled, lower, upper)
    normalized = (normalized - lower) / (upper - lower)  # avoid division by zero

    return normalized

def run_maisi():
    import json5 as json
    from monai.bundle import ConfigParser
    config = json.load(open(os.path.join(PROJECT_ROOT_DIR, "medVAE_baselines",'config_maisi3d-ddpm.json'), 'r'))
    args = argparse.Namespace()
    # add val_sliding_window_patch_size to args
    # set the attributes of args from config
    for k, v in config.items():
        setattr(args, k, v)
    parser = ConfigParser(vars(args))
    parser.parse(True)
    autoencoder =  parser.get_parsed_content("autoencoder_def", instantiate=True)
    # load the trained autoencoder
    trained_autoencoder_path = "/path/to/OUTPUT_ROOT/baseline_vae/autoencoder_epoch273.pt"
    ckpt  =  torch.load(trained_autoencoder_path, map_location='cpu')
    autoencoder.load_state_dict(ckpt, strict=True)
    autoencoder = autoencoder.to(device)
    autoencoder = torch.compile(autoencoder)  # compile the model for better performance

    # Our dataset
    from dense_conv_baseline.dataset import DenseVoxelDataset

    cfg = load_config()

    dataset = DenseVoxelDataset(
            cfg=cfg,
            split="test",
            normalize=True,
            augment=False,
        )
    #print(dataset[0])

    loader = DataLoader(dataset, batch_size=1, shuffle=False)

    fsc_auc_list = []
    l1_list = []
    args.val_sliding_window_patch_size = [64, 64, 64]  # Try to make it as big as possible while fitting in GPU memory
    def dynamic_infer(inferer, model, images):
        if torch.numel(images[0:1, 0:1, ...]) < math.prod(inferer.roi_size):
            return model(images)
        else:
            return inferer(network=model, inputs=images)
    output_dir = "/path/to/OUTPUT_ROOT/baseline_vae/maisi_autoencoder_reconstructions"
    os.makedirs(output_dir, exist_ok=True)
    for idx_, batch in enumerate(loader):
        filename = batch["filename"][0]  # Extract filename from batch
        preprocessed = batch['dense_occupancy'].to(device)  # move to device

        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
            # reconstructed_normalized, _, _ = autoencoder(preprocessed)
            z_mu, _ = autoencoder.encode(preprocessed)
            # reconstructed_normalized = autoencoder.decode(z_mu)
            reconstructed_normalized = sliding_window_inference(
                    inputs=z_mu,
                    roi_size=args.val_sliding_window_patch_size,
                    sw_batch_size=1,
                    predictor=autoencoder.decode,
                    mode="gaussian",
                    overlap=0.5,
                    sw_device=device,
                    device=torch.device("cpu"),
                    progress=True,
                ).detach()
            reconstructed_normalized = autoencoder.reconstruct(preprocessed)

        reconstructed = torch.clamp(reconstructed_normalized, 0.0, 1.0)  # clamp to [0, 1] range

        print(f"reconstructed shape: {reconstructed.shape}")


        # centercrop preprocessed and reconstructed tensors by shape
        preprocessed = preprocessed.squeeze().cpu().numpy()
        reconstructed = reconstructed.squeeze().cpu().numpy()

        pred_dense = (reconstructed >= 0.5).astype(np.uint8)

        safe_name = Path(os.path.basename(filename)).name.replace(".nii.gz", "").replace(".nii", "")
        
        pred_zyx = pred_dense.transpose(2, 1, 0)
        affine = np.eye(4, dtype=np.float32)
        nib.save(nib.Nifti1Image(pred_zyx.astype(np.uint8), affine), output_dir / f"{safe_name}_pred.nii.gz")

        print(f"{filename} processed ans saved.")

def run_med_vae():
    from medvae import MVAE
    model = MVAE(model_name="medvae_4_1_3d", modality="ct").to(device)
    model = torch.compile(model)  # compile the model for better performance

    # Our dataset
    from dense_conv_baseline.dataset import DenseVoxelDataset

    cfg = load_config()
    output_dir = cfg.medvae_reconstruction_dir
    os.makedirs(output_dir, exist_ok=True)

    dataset = DenseVoxelDataset(
            cfg=cfg,
            split="test",
            normalize=True,
            augment=False,
        )
    #print(dataset[0])

    loader = DataLoader(dataset, batch_size=1, shuffle=False)

    for idx_, batch in enumerate(loader):
        preprocessed = batch['dense_occupancy'].to(device)  # move to device
        filename = batch["filename"][0]  # Extract filename from batch
        with torch.no_grad():
            input = (preprocessed-0.5)/0.5
            latent = model.encode(input)
            reconstructed_normalized = model.decode(latent)

        reconstructed = reconstructed_normalized * 0.5 + 0.5  # rescale back to [0, 1] range
        reconstructed = torch.clamp(reconstructed, 0.0, 1.0)  # clamp to [0, 1] range

        print(f"reconstructed shape: {reconstructed.shape}")
        pred_dense = (reconstructed >= 0.5).squeeze().cpu().numpy().astype(np.uint8)

        safe_name = Path(os.path.basename(filename)).name.replace(".nii.gz", "").replace(".nii", "")
        
        pred_zyx = pred_dense.transpose(2, 1, 0)
        affine = np.eye(4, dtype=np.float32)
        nib.save(nib.Nifti1Image(pred_zyx.astype(np.uint8), affine), os.path.join(output_dir, f"{safe_name}_pred.nii.gz"))

        print(f"{filename} processed and saved.")


if __name__ == "__main__":
    run_med_vae()

