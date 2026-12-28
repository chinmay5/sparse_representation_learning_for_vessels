"""
TopCoW posterior-communicating-artery (PCom) task (no PCom vs one or two PComs present): the cases with their saved outer 3
folds, and the settings of the methods that are specific to it. Run through representation_learning.run (see README).

Only the 125 CTA scans are used (one per patient, so the plain folds cannot split a patient). The outer folds are not created
by the task: <paths.OUTPUT_ROOT>/topcow/folds.json must exist (same format as the folds of the other tasks). The epoch is
selected by the lowest inner-val loss (LossSelectedMulticlassTask), and the dense MAISI CNN head, the graph networks and the
two SparseVAE readouts are run over a grid of dropout x weight decay (REGULARISATION_GRID, selected per seed and outer fold by the inner-val
loss, see run.py). The MONAI ResNet / ViT get the 320x320x320 full-resolution dense mask (no resizing: any reduction happens
inside the model).
"""
import os

from representation_learning.datasets.topcow import (
    FULLRES_VOL_SIZE,
    NUM_CLASSES,
    TASK_NAME,
    TopCowDenseDataset,
    TopCowSegmentationDataset,
    labels_from_file_list,
)
from representation_learning.experiments.common import RESNET_SETTINGS, CaseTable
from representation_learning.methods.folds import load_fold_indices
from representation_learning.methods.multiclass import LossSelectedMulticlassTask
from representation_learning.paths import folds_path

MASK_FOLDER = "topcow_cropped"  # folder of the masks (cfg.data.topcow_isotropic_cropped) and of their Voreen graphs
DENSE_INPUT_DATASET = TopCowDenseDataset  # dense MAISI extraction input
VIT_CONFIG = {
    "img_size": FULLRES_VOL_SIZE,
    "patch_size": (32, 32, 32),
    "hidden_size": 384,
    "mlp_dim": 512,
    "num_layers": 8,
    "num_heads": 8,
    "dropout_rate": 0.0,
    "spatial_dims": 3,
    "post_activation": None,  # raw logits
}
MONAI_SETTINGS = {
    "resnet3d": RESNET_SETTINGS,
    "vit3d": {
        "model": {"model_type": "vit", "vit_config": VIT_CONFIG},
        "lr": 3e-4,
        "weight_decay": 0.1,
        "batch_size": 16,
        "drop_last_train": False,
    },
}
# Dense MAISI + CNN head (the batch size is in the package config); dropout and weight decay are those of REGULARISATION_GRID.
DENSE_CNN_SETTINGS = {"lr": 1e-3}
# (dropout, weight decay) configs of the methods in SWEEP_METHODS, in the order of the selection ties (dropout outer loop): the
# dropout of the CNN head / graph / token network layers and the AdamW weight decay (the other settings are those of the package config).
REGULARISATION_GRID = tuple((dropout, weight_decay) for dropout in (0.2, 0.5, 0.8) for weight_decay in (1e-3, 1e-1))
SWEEP_METHODS = ("dense_cnn", "gin", "gcn", "sage", "gatv2", "sparse_vae_readout", "sparse_vae_readout_trainable_proj")


def load_case_table(cfg):
    mask_paths = TopCowSegmentationDataset(cfg).data
    labels = labels_from_file_list(mask_paths, cfg)
    path = folds_path(TASK_NAME)
    if not os.path.exists(path):
        raise FileNotFoundError(f"The outer folds of {TASK_NAME} are not created by the task, copy them to {path}.")
    basenames = [os.path.basename(mask_path) for mask_path in mask_paths]
    task = LossSelectedMulticlassTask(NUM_CLASSES)
    return CaseTable(
        task_name=TASK_NAME,
        mask_paths=mask_paths,
        labels=labels,
        folds=load_fold_indices(path, basenames),
        task=task,
        volume_size_xyz=FULLRES_VOL_SIZE,
        graph_dir=os.path.join(cfg.rep_learning.graph_root, MASK_FOLDER),
    )
