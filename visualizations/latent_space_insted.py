"""
t-SNE of the INSTED latent spaces: ours (sparse VAE latent) and the dense MAISI VAE baseline.

Run from the repository root:
    python -m visualizations.latent_space_insted
"""
import os

os.environ["SPARSE_ATTN_BACKEND"] = "xformers"

import numpy as np

from environment_setup import PROJECT_ROOT_DIR, load_config
from representation_learning.datasets.insted import InstedSegmentationDataset
from representation_learning.features.dense_maisi import DENSE_MAISI_FEATURES_INSTED, load_dense_maisi_xy
from representation_learning.features.sparse_vae import (
    get_feature_name,
    get_sparse_features_and_labels,
    get_vae_checkpoint_path,
)
from visualizations.tsne import plot_viz

VOXEL_GRID_SIZE = (80, 80, 104)  # Dense feature grid is fixed/padded to this shape
VIZ_DIR = os.path.join(PROJECT_ROOT_DIR, "outputs", "latent_space_viz")
PLOTS_DIR = os.path.join(VIZ_DIR, "plots")
TSNE_PERPLEXITY = 10.0  # the same t-SNE perplexity for both latent spaces


def flattened_features_and_labels(features_and_labels_list):
    """(N, 80x80x104xC) matrix of the flattened dense grids, and the labels."""
    dense_grids, labels = zip(*features_and_labels_list)
    return np.concatenate([grid.reshape(1, -1) for grid in dense_grids], axis=0), labels


if __name__ == "__main__":
    cfg = load_config()
    dataset = InstedSegmentationDataset(cfg=cfg)

    features, labels = flattened_features_and_labels(
        get_sparse_features_and_labels(
            checkpoint_path=get_vae_checkpoint_path(cfg),
            dataset=dataset,
            voxel_grid_size=VOXEL_GRID_SIZE,
            cache_path=os.path.join(VIZ_DIR, f"dense_grid_features_and_labels_{get_feature_name(cfg)}.pkl"),
        )
    )
    plot_viz(
        dense_features=features,
        labels=labels,
        outdir=os.path.join(PLOTS_DIR, get_feature_name(cfg)),
        dense_tsne_perplexity=TSNE_PERPLEXITY,
        title_postfix=f"VAEsselSparse ({get_feature_name(cfg)})",
    )

    # Dense VAE baseline.
    features, labels = load_dense_maisi_xy(DENSE_MAISI_FEATURES_INSTED)
    plot_viz(
        dense_features=features,
        labels=labels,
        outdir=os.path.join(PLOTS_DIR, "dense_baseline"),
        dense_tsne_perplexity=TSNE_PERPLEXITY,
        title_postfix="Dense VAE",
    )
