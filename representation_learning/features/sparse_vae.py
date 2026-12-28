"""
Our sparse VAE (VesselSparse) latents, densified onto the task's latent grid (voxel_grid_size). The latent is a
posterior SAMPLE (mean + std * eps), one fixed-seed draw per case (features/sampling.py). Also the frozen VAE and the
posterior-mean latent tokens used by graphs/inputs.py.
"""
import os
import pickle

os.environ["SPARSE_ATTN_BACKEND"] = "xformers"

import torch
from tqdm import tqdm

from direct3d_s2.utils.util import instantiate_from_config
from inference_vae_ours import convert_sparse_features_to_dense_3d_grid
from environment_setup import PROJECT_ROOT_DIR
from inference_vae_ours import SparseVAEWrapper
from representation_learning.features.sampling import seeded_posterior_draw


# Feature name of each VAE variant (cfg.model.type): the cache directory features/<name>/ and the method names
# rf_<name> / mlp_<name>. Both variants are trained by train_vae.py (occupancy + skeleton recall).
FEATURE_NAMES = {
    "sparse_vae_384": "sparse_vae_skel_recall_384",
    "sparse_vae_no_transformer_384": "sparse_vae_no_transformer_skel_recall_384",
}
# The VAE variants whose encoder (normalized_features, out_layer) the projection readout uses (graphs/inputs.py).
PROJECTION_MODEL_TYPES = ("sparse_vae_384", "sparse_vae_no_transformer_384")
# Project-config key of the checkpoint of each VAE variant.
CHECKPOINT_KEYS = {
    "sparse_vae_384": "vae_checkpoint",
    "sparse_vae_no_transformer_384": "vae_no_transformer_checkpoint",
}


def get_feature_name(cfg):
    if cfg.model.type not in FEATURE_NAMES:
        raise ValueError(f"Unknown VAE type: {cfg.model.type}")
    return FEATURE_NAMES[cfg.model.type]


def get_vae_checkpoint_path(cfg):
    if cfg.model.type not in CHECKPOINT_KEYS:
        raise ValueError(f"Unknown VAE type: {cfg.model.type}")
    key = CHECKPOINT_KEYS[cfg.model.type]
    checkpoint_path = os.path.join(PROJECT_ROOT_DIR, cfg[key])
    print(f"model.type={cfg.model.type}: using VAE checkpoint {checkpoint_path}")
    return checkpoint_path


def load_frozen_vae(cfg, checkpoint_path, device):
    """Load the configured SparseVAE and freeze it for token extraction."""
    vae = instantiate_from_config(cfg.model[cfg.model.type])
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    vae.load_state_dict(checkpoint["vae"])
    return vae.to(device).eval().requires_grad_(False)


@torch.inference_mode()
def extract_latent_tokens(vae, sample, device):
    """Return the posterior-mean features and XYZ positions of one sample's active tokens."""
    coords = sample["coords"].to(device=device, dtype=torch.int32)
    occupancy = sample["sparse_occupancy"].to(
        device=device, dtype=next(vae.parameters()).dtype
    )
    batch = {
        "sparse_index": coords,
        "sparse_occupancy": occupancy,
        "batch_idx": torch.zeros(coords.shape[0], device=device, dtype=torch.long),
    }
    latent, _ = vae.encode(batch, sample_posterior=False)
    return {
        "features": latent.feats.to(device="cpu", dtype=torch.float32).contiguous(),
        "coords": latent.coords[:, 1:].to(device="cpu", dtype=torch.int32).contiguous(),
        "filename": sample["filename"],
    }


@torch.inference_mode()
def get_sparse_features_and_labels(checkpoint_path, dataset, voxel_grid_size, cache_path):
    """
    Cached list of (dense_grid (X,Y,Z,C), label), one per dataset item, in dataset order. The grid holds a posterior
    sample, drawn once per case with the seed SAMPLING_SEED + dataset index.
    """
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    if os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            cached = pickle.load(f)
        if not isinstance(cached, list):
            raise ValueError(f"Invalid cache format in {cache_path}: expected list, got {type(cached)}")
        if len(cached) == 0 or not all(isinstance(item, tuple) and len(item) == 2 for item in cached):
            raise ValueError(f"Invalid cache format in {cache_path}: expected non-empty list of (dense_feature, label).")
        return cached

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vae_wrapper = SparseVAEWrapper(device=device, checkpoint_path=checkpoint_path)

    latent_feat_with_labels_list = []
    for idx in tqdm(range(len(dataset)), desc="Extracting latent features"):
        sample = dataset[idx]
        sparse_coords = sample["coords"].cpu().numpy()
        sparse_occ = sample["sparse_occupancy"].cpu().numpy()

        with seeded_posterior_draw(idx):
            latent, _ = vae_wrapper.encode(sparse_occ, sparse_coords, sample_posterior=True)
        dense_grid = (
            convert_sparse_features_to_dense_3d_grid(latent.feats, latent.coords[:, 1:], voxel_grid_size)
            .squeeze(0)
            .permute(1, 2, 3, 0)
            .contiguous()
            .cpu()
            .numpy()
        )
        if dense_grid.ndim != 4:
            raise ValueError(f"Expected dense grid (X,Y,Z,C), got {dense_grid.shape}")
        latent_feat_with_labels_list.append((dense_grid, sample["label"]))

    tmp_cache_path = f"{cache_path}.tmp"
    with open(tmp_cache_path, "wb") as f:
        pickle.dump(latent_feat_with_labels_list, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp_cache_path, cache_path)
    return latent_feat_with_labels_list
