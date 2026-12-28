"""
Case table and settings shared by the task modules (experiments/insted.py, topcow.py, topaneu.py).

A task module defines the cases of one dataset (load_case_table), the label task, the dense MAISI extraction and the per-task
settings of the dense MAISI CNN head (DENSE_CNN_SETTINGS) and of the MONAI baselines (MONAI_SETTINGS, ViT config). Every method of a
task reads the same CaseTable: the cases in the order of the saved folds, so every method is evaluated on the same outer
folds.
"""
import os
from dataclasses import dataclass

import numpy as np

from representation_learning.datasets.common import load_or_build_sparse_coords
from representation_learning.graphs.voreen_graph import graph_vtp_path
from representation_learning.paths import sparse_coords_cache_path

# Downsampling of our SparseVAE: the latent grid is the volume size / LATENT_STRIDE.
LATENT_STRIDE = 8
# ResNet3D of every task: MONAI resnet10 whose 7^3 stem conv has stride 4 (with the max-pool: a 40^3 feature map on a 320^3
# input, 80x80x104 on INSTED's 640x640x832), trained with its last incomplete inner-train batch dropped so BatchNorm never
# sees a single-sample batch.
RESNET_SETTINGS = {
    "model": {"model_type": "resnet", "resnet_depth": 10, "resnet_stem_stride": 4},
    "lr": 3e-4,
    "weight_decay": 0.0,
    "batch_size": 4,
    "drop_last_train": True,
}


@dataclass
class CaseTable:
    task_name: str
    mask_paths: list  # in the order of the saved folds
    labels: np.ndarray  # (N,) class index
    folds: list  # outer folds {"fold", "train_idx", "val_idx"}
    task: object  # MulticlassTask / LossSelectedMulticlassTask / PatientGroupedMulticlassTask
    volume_size_xyz: tuple  # (X, Y, Z) size of every cropped mask
    graph_dir: str  # <graph_root>/<mask folder name>: <stem>_graph.vtp of every mask

    @property
    def num_outputs(self):
        return self.task.num_outputs

    @property
    def basenames(self):
        return [os.path.basename(path) for path in self.mask_paths]

    @property
    def graph_paths(self):
        return [graph_vtp_path(self.graph_dir, basename) for basename in self.basenames]

    @property
    def latent_grid_size(self):
        return tuple(size // LATENT_STRIDE for size in self.volume_size_xyz)


def load_mask_coords(cases):
    """{mask path: (K,3) int32 occupied-voxel coords in (X, Y, Z)} of the cases' masks (the sparse coords cache, built on first use)."""
    return load_or_build_sparse_coords(cases.mask_paths, sparse_coords_cache_path(cases.task_name))


def check_graph_files(cases):
    """Raises if a case has no Voreen graph file."""
    missing = [path for path in cases.graph_paths if not os.path.exists(path)]
    if missing:
        raise FileNotFoundError(f"{len(missing)} Voreen graphs of {cases.task_name} are missing, e.g. {missing[0]}")


def check_feature_labels(cases, labels, source):
    """Raises unless the labels stored with cached features are those of the cases."""
    if not np.array_equal(np.asarray(labels), cases.labels):
        raise ValueError(f"The labels of the {source} features differ from the labels of the {cases.task_name} cases.")
