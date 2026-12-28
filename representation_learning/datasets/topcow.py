"""TopCoW datasets: posterior communicating artery (PCom) absent (0) / present (1), from the per-case YAML annotation."""
import glob
import os

import numpy as np
import yaml
from torch.utils.data import Dataset

from representation_learning.datasets.common import load_seg_xyz

TASK_NAME = "topcow"  # output root <paths.OUTPUT_ROOT>/topcow/

NUM_CLASSES = 2  # no PCom present / at least one PCom present
# (X,Y,Z) size of every cropped 0.5 mm TopCoW segmentation, preprocessing/topcow.py's TARGET_ZYX read through
# load_seg_xyz (checked against the NIfTI headers by DenseMaskDataset).
FULLRES_VOL_SIZE = (320, 320, 320)


def pcom_count_from_dataset(cfg, basename: str) -> int:
    """Number of present PComs (L-Pcom + R-Pcom) in the scan's YAML annotation."""
    yaml_filename = basename.replace(".nii.gz", ".yml")
    label_yaml = os.path.join(cfg.data.topcow_label_loc, yaml_filename)
    if not os.path.exists(label_yaml):
        raise FileNotFoundError(f"Label metadata not found for sample {basename}: {label_yaml}")

    with open(label_yaml, "r") as f:
        data = yaml.safe_load(f)

    pcoms = []
    for side in ("L-Pcom", "R-Pcom"):
        if "posterior" not in data or side not in data["posterior"]:
            raise KeyError(f"Missing key (posterior, {side}) in label metadata: {label_yaml}")
        value = int(data["posterior"][side])
        if value not in (0, 1):
            raise ValueError(f"Expected binary value 0/1 for (posterior, {side}), got {value} in {label_yaml}")
        pcoms.append(value)
    return sum(pcoms)


def pcom_label_from_dataset(cfg, basename: str) -> int:
    """0 if the scan has no PCom, 1 if it has one or two."""
    return int(pcom_count_from_dataset(cfg, basename) > 0)


def labels_from_file_list(file_list, cfg):
    return np.asarray([pcom_label_from_dataset(cfg, os.path.basename(p)) for p in file_list], dtype=np.int64)


class TopCowSegmentationDataset(Dataset):
    """File list of cfg.data.topcow_isotropic_cropped (unsorted glob order; it defines the saved fold indices)."""

    def __init__(self, cfg):
        self.cfg = cfg
        folder_loc = cfg.data.topcow_isotropic_cropped
        self.data = glob.glob(os.path.join(folder_loc, "*.nii.gz"))
        if len(self.data) == 0:
            raise RuntimeError(f"No TOPCOW NIfTI files found in {folder_loc}.")

    def __len__(self):
        return len(self.data)


class TopCowDenseDataset(TopCowSegmentationDataset):
    """Full-resolution dense occupancy input for the dense MAISI VAE baseline."""

    def __getitem__(self, idx):
        sample = self.data[idx]
        basename = os.path.basename(sample)
        return {
            "filename": basename,
            "label": pcom_label_from_dataset(self.cfg, basename),
            "dense_input": load_seg_xyz(sample)[None, ],  # (1,X,Y,Z) binary occupancy grid
        }
