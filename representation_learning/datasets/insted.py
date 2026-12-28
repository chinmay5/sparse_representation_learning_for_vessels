"""INSTED datasets: 3-class disease label (healthy / aneurysm / stenosis) parsed from the filename."""
import glob
import os

import numpy as np
from torch.utils.data import Dataset

from representation_learning.datasets.common import load_seg_xyz, sparse_occupancy_from_grid

TASK_NAME = "insted"  # output root <paths.OUTPUT_ROOT>/insted/

LABEL_MAP = {
    0: "healthy",
    1: "aneurysm",
    2: "stenosis",
}
NUM_CLASSES = len(LABEL_MAP)
# (X,Y,Z) size of every cropped INSTED segmentation, preprocessing/insted.py's TARGET_ZYX = (640, 640, 832) read through
# load_seg_xyz (the NIfTIs are stored (Z,Y,X) = (832, 640, 640); checked against the headers by DenseMaskDataset).
FULLRES_VOL_SIZE = (640, 640, 832)


def disease_label_from_basename(basename: str) -> int:
    if "healthy" in basename:
        return 0
    if "IA" in basename:
        return 1
    if "stenosis" in basename:
        return 2
    raise ValueError(f"Unknown disease label in filename: {basename}")


def labels_from_file_list(file_list):
    return np.asarray([disease_label_from_basename(os.path.basename(p)) for p in file_list], dtype=np.int64)


def list_insted_files(folder_loc):
    """Unsorted glob order, then class filter: this order defines the saved fold indices, do not sort."""
    data = glob.glob(os.path.join(folder_loc, "*.nii.gz"))
    return [x for x in data if ("healthy" in x) or ("IA" in x) or ("stenosis" in x)]


class InstedSegmentationDataset(Dataset):
    """Sparse occupancy (coords + ones) of every INSTED segmentation in cfg.data.aneur_isotropic_cropped."""

    def __init__(self, cfg):
        folder_loc = cfg.data.aneur_isotropic_cropped
        self.data = list_insted_files(folder_loc)
        if len(self.data) == 0:
            raise RuntimeError(f"No aneurysm/healthy/stenosis NIfTI files found in {folder_loc}.")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]
        coords, occupancy = sparse_occupancy_from_grid(load_seg_xyz(sample))
        basename = os.path.basename(sample)
        return {
            "coords": coords,
            "sparse_occupancy": occupancy,
            "filename": basename,
            "label": disease_label_from_basename(basename),
        }


class AnuerysmDenseDataset(InstedSegmentationDataset):
    """Full-resolution dense occupancy input for the dense MAISI VAE baseline."""

    def __getitem__(self, idx):
        sample = self.data[idx]
        basename = os.path.basename(sample)
        return {
            "filename": basename,
            "label": disease_label_from_basename(basename),
            "dense_input": load_seg_xyz(sample)[None, ],  # (1,X,Y,Z) binary occupancy grid
        }
