"""
Model inputs of every case of a task: the Voreen graph (node features: voxel xyz / volume size and degree), the frozen
SparseVAE tokens (features: the 2 latent channels and the latent xyz / latent grid size) and the frozen SparseVAE encoder
features (the 384 features per token before the encoder's output layer and the latent xyz / latent grid size), as torch_geometric Data in the
case order of the CaseTable. All are cached (representation_learning/paths.py graphs_cache_path, tokens_cache_path,
encoder_features_cache_path).
    load_or_build_graphs : Is used for the processed graphs of a task.
    append_mean_incident_radius : Is used for the radius node feature of the graphs.
    load_or_extract_tokens : Is used for the frozen posterior-mean SparseVAE tokens of a task.
    load_or_extract_encoder_features : Is used for the frozen encoder features of a task.
    load_posterior_mean_projection : Is used for the initial weights of the trainable projection of the encoder features.
    attach_labels : Is used for setting y.
"""
import os

os.environ["SPARSE_ATTN_BACKEND"] = "xformers"

import torch
from torch_geometric.data import Data
from torch_geometric.utils import scatter
from tqdm import tqdm

from direct3d_s2.modules import sparse as sp
from representation_learning.experiments.common import check_graph_files, load_mask_coords
from representation_learning.features.sparse_vae import (
    PROJECTION_MODEL_TYPES,
    extract_latent_tokens,
    get_feature_name,
    get_vae_checkpoint_path,
    load_frozen_vae,
)
from representation_learning.graphs.voreen_graph import AVG_RADIUS_COLUMN, build_graph_data, graph_vtp_path
from representation_learning.paths import encoder_features_cache_path, graphs_cache_path, tokens_cache_path


def token_provenance(cfg):
    """The frozen encoder the tokens come from: its checkpoint path and cfg.model.type."""
    return {"vae_checkpoint": get_vae_checkpoint_path(cfg), "model_type": str(cfg.model.type)}


def load_cache(path, basenames, metadata=None):
    """
    The cached list of Data of `path`, or None if absent; raises if it was built for other cases or with other
    metadata (None for the graph caches, token_provenance for the token caches).
    """
    if not os.path.exists(path):
        return None
    cached = torch.load(path, weights_only=False)
    if cached["basenames"] != basenames:
        raise ValueError(f"{path} was built for other cases than the current dataset (or their order); delete it.")
    if cached.get("metadata") != metadata:
        raise ValueError(f"{path} was built with {cached.get('metadata')}, the current config has {metadata}; delete it.")
    return cached["data"]


def save_cache(path, basenames, data, metadata=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary_path = f"{path}.tmp"
    torch.save({"basenames": basenames, "metadata": metadata, "data": data}, temporary_path)
    os.replace(temporary_path, path)


def load_or_build_graphs(cases):
    """Graph Data of every case (build_graph_data), cached."""
    path = graphs_cache_path(cases.task_name)
    graphs = load_cache(path, cases.basenames)
    if graphs is None:
        check_graph_files(cases)
        graphs = [
            build_graph_data(graph_vtp_path(cases.graph_dir, os.path.basename(mask_path)), mask_path, cases.volume_size_xyz)
            for mask_path in tqdm(cases.mask_paths, desc=f"Graphs {cases.task_name}")
        ]
        save_cache(path, cases.basenames, graphs)
    return graphs


def append_mean_incident_radius(data_list):
    """
    x = [x, mean avg_radius (mm) of the edges of the node (0 for a node without edge)] on every Data (in place), then drops the
    edge_attr, which no network reads.
    """
    for data in data_list:
        radius = scatter(
            data.edge_attr[:, AVG_RADIUS_COLUMN], data.edge_index[0], dim=0, dim_size=data.num_nodes, reduce="mean"
        )
        data.x = torch.cat([data.x, radius.unsqueeze(1)], dim=1)
        del data.edge_attr
    return data_list


def token_data(features, coords, grid_size):
    """Data with x = [features, coords / grid_size] for one case's tokens (features (T,C), integer coords (T,3))."""
    normalised = coords.float() / torch.as_tensor(grid_size, dtype=torch.float32)
    return Data(x=torch.cat([features, normalised], dim=1))


@torch.inference_mode()
def extract_encoder_features(vae, sample, device):
    """The features and xyz positions of one sample's active tokens before the output layer of the encoder (normalized_features of SparseSDFEncoder / SparseNoTransformerEncoder)."""
    coords = sample["coords"].to(device=device, dtype=torch.int32)
    occupancy = sample["sparse_occupancy"].to(device=device, dtype=next(vae.parameters()).dtype)
    batch_index = torch.zeros((len(coords), 1), device=device, dtype=torch.int32)
    tokens = vae.encoder.normalized_features(sp.SparseTensor(occupancy, torch.cat([batch_index, coords], dim=-1)))
    return {
        "features": tokens.feats.to(device="cpu", dtype=torch.float32).contiguous(),
        "coords": tokens.coords[:, 1:].to(device="cpu", dtype=torch.int32).contiguous(),
        "filename": sample["filename"],
    }


def encode_cases(cfg, cases, device, description, encode_sample):
    """
    Data (token_data) of every case from the occupancy of the sparse coords cache, encoded by the frozen VAE of cfg.model.type:
    encode_sample(vae, sample, device) -> {"features" (T, C), "coords" (T, 3)}.
    """
    vae = load_frozen_vae(cfg, get_vae_checkpoint_path(cfg), device)
    mask_coords = load_mask_coords(cases)
    grid_size = cases.latent_grid_size
    data = []
    for mask_path in tqdm(cases.mask_paths, desc=f"{description} {cases.task_name}"):
        coords = torch.from_numpy(mask_coords[mask_path])
        sample = {
            "coords": coords,
            "sparse_occupancy": torch.ones((len(coords), 1), dtype=torch.float32),
            "filename": os.path.basename(mask_path),
        }
        encoded = encode_sample(vae, sample, device)
        if (encoded["coords"].max(dim=0).values >= torch.as_tensor(grid_size)).any():
            raise ValueError(f"{mask_path}: latent coordinate outside the latent grid {grid_size}")
        data.append(token_data(encoded["features"], encoded["coords"], grid_size))
    return data


def load_or_extract_tokens(cfg, cases, device):
    """
    Posterior-mean latent tokens of the SparseVAE of cfg.model.type for every case, from the mask occupancy of the sparse
    coords cache, encoded as in features/sparse_vae.py extract_latent_tokens, cached.
    """
    path = tokens_cache_path(cases.task_name, get_feature_name(cfg))
    provenance = token_provenance(cfg)
    tokens = load_cache(path, cases.basenames, provenance)
    if tokens is None:
        tokens = encode_cases(cfg, cases, device, "Tokens", extract_latent_tokens)
        save_cache(path, cases.basenames, tokens, provenance)
    return tokens


def check_projection_model_type(cfg):
    if cfg.model.type not in PROJECTION_MODEL_TYPES:
        raise ValueError(f"The encoder features and their projection are defined for model.type in {PROJECTION_MODEL_TYPES}, got {cfg.model.type}.")


def load_or_extract_encoder_features(cfg, cases, device):
    """Frozen encoder features (extract_encoder_features) of the SparseVAE of cfg.model.type for every case, as load_or_extract_tokens, cached."""
    check_projection_model_type(cfg)
    path = encoder_features_cache_path(cases.task_name, get_feature_name(cfg))
    provenance = token_provenance(cfg)
    features = load_cache(path, cases.basenames, provenance)
    if features is None:
        features = encode_cases(cfg, cases, device, "Encoder features", extract_encoder_features)
        save_cache(path, cases.basenames, features, provenance)
    return features


def load_posterior_mean_projection(cfg):
    """(weight (latent channels, features), bias (latent channels,)): the rows of the encoder's output layer that give the posterior mean."""
    check_projection_model_type(cfg)
    out_layer = load_frozen_vae(cfg, get_vae_checkpoint_path(cfg), torch.device("cpu")).encoder.out_layer
    num_latent_channels = out_layer.out_features // 2  # the output layer gives (mean | logvar)
    return out_layer.weight[:num_latent_channels].clone(), out_layer.bias[:num_latent_channels].clone()


def attach_labels(data_list, labels):
    """Sets y = (1,) class index on every Data, so that batches carry (B,)."""
    for data, label in zip(data_list, labels):
        data.y = torch.as_tensor(label, dtype=torch.long).unsqueeze(0)
    return data_list
