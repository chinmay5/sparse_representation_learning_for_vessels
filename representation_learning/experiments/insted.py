"""
INSTED 3-class (healthy / aneurysm / stenosis) task: the cases with their saved stratified outer 3 folds, and the settings
of the methods that are specific to it. Run through representation_learning.run (see README).

The MONAI ResNet / ViT get the 640x640x832 full-resolution dense mask (no resizing: any reduction happens inside the model).
"""
import os

from representation_learning.datasets.insted import (
    FULLRES_VOL_SIZE,
    NUM_CLASSES,
    TASK_NAME,
    AnuerysmDenseDataset,
    labels_from_file_list,
    list_insted_files,
)
from representation_learning.experiments.common import RESNET_SETTINGS, CaseTable
from representation_learning.methods.folds import get_or_create_folds
from representation_learning.methods.multiclass import MulticlassTask
from representation_learning.paths import folds_path

RANDOM_STATE = 42  # seed of the outer folds
MASK_FOLDER = "aneur_cropped"  # folder of the masks (cfg.data.aneur_isotropic_cropped) and of their Voreen graphs
DENSE_INPUT_DATASET = AnuerysmDenseDataset  # dense MAISI extraction input
# ViT: MONAI defaults except for the values below (learnable position embeddings). Patch 64 on the full-resolution input gives
# a 10x10x13 = 1300 token grid (640 / 64, 832 / 64 are integers, so EndPaddedViT adds no padding and equals MONAI's ViT); the
# patch embedding alone has 64^3 x 384 = 101M weights.
VIT_CONFIG = {
    "img_size": FULLRES_VOL_SIZE,
    "patch_size": (64, 64, 64),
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
        "weight_decay": 1e-3,
        "batch_size": 4,
        "drop_last_train": False,
    },
}
# Dense MAISI + CNN head (the batch size is in the package config).
DENSE_CNN_SETTINGS = {"lr": 3e-4, "weight_decay": 1e-2, "dropout": 0.6}
SWEEP_METHODS = ()  # no regularisation sweep


def load_case_table(cfg):
    mask_paths = list_insted_files(cfg.data.aneur_isotropic_cropped)
    labels = labels_from_file_list(mask_paths)
    task = MulticlassTask(num_classes=NUM_CLASSES)
    return CaseTable(
        task_name=TASK_NAME,
        mask_paths=mask_paths,
        labels=labels,
        folds=get_or_create_folds(labels, mask_paths, RANDOM_STATE, folds_path(TASK_NAME), task),
        task=task,
        volume_size_xyz=FULLRES_VOL_SIZE,
        graph_dir=os.path.join(cfg.rep_learning.graph_root, MASK_FOLDER),
    )
