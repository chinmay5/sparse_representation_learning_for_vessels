"""
Builds the caches of one task in one process (folds, sparse coords, Voreen graphs, and for the sparse VAE of model.type its
frozen tokens and latent grids, plus its encoder features (both VAE variants, PROJECTION_MODEL_TYPES in features/sparse_vae.py)), so that the jobs that run in parallel afterwards
only read them:
    python -m representation_learning.prepare rep_learning.task=insted
The dense MAISI latents are not extracted here (INSTED needs a >48 GB GPU, see features/dense_maisi_extract.py); the dense MAISI
methods extract them on first use.
"""
import os

os.environ["SPARSE_ATTN_BACKEND"] = "xformers"

import torch

from representation_learning.config import load_rep_config
from representation_learning.experiments.common import check_graph_files, load_mask_coords
from representation_learning.experiments.registry import load_case_table
from representation_learning.features.sparse_vae import PROJECTION_MODEL_TYPES
from representation_learning.graphs.inputs import (
    load_or_build_graphs,
    load_or_extract_encoder_features,
    load_or_extract_tokens,
)
from representation_learning.paths import dense_maisi_features_path
from representation_learning.runners import load_sparse_vae_features


def main():
    cfg = load_rep_config()
    task = cfg.rep_learning.task
    cases = load_case_table(cfg, task)
    print(f"{task}: {len(cases.mask_paths)} cases, {len(cases.folds)} outer folds")
    load_mask_coords(cases)
    check_graph_files(cases)
    load_or_build_graphs(cases)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    load_or_extract_tokens(cfg, cases, device)
    if cfg.model.type in PROJECTION_MODEL_TYPES:  # the encoder features are only used by the projection readout
        load_or_extract_encoder_features(cfg, cases, device)
    load_sparse_vae_features(cfg, cases)
    dense_path = dense_maisi_features_path(task)
    if not os.path.exists(dense_path):
        print(f"Dense MAISI latents are missing: {dense_path}")


if __name__ == "__main__":
    main()
