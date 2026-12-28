"""
TopAneu datasets: vessel masks, aneurysm locations, patient ids, and the saccular (0) / non-saccular (1) cases.

The label of a scan comes from its aneurysm type mask (cfg.data.topaneu_type_mask_loc/<basename>; 0 background, 1 saccular,
2 dissecting, 3 fusiform):
    only value 1 present            -> class 0 saccular
    only values from {2, 3} present -> class 1 non-saccular (dissecting / fusiform)
    value 1 and a value of {2, 3}   -> dropped (mixed)
    no aneurysm voxel               -> dropped; checked against the location JSON of the scan, which must agree
Of the 415 scans, 111 have no aneurysm and 10 are mixed, which leaves 294 (251 saccular, 43 non-saccular).
    location_ids_from_dataset : Is used for reading the aneurysm locations of a scan.
    presence_label_from_dataset : Is used for deriving whether a scan has an aneurysm.
    patient_id_from_basename : Is used for grouping repeat scans of one patient.
    patient_ids_from_file_list : Is used for collecting the patient groups.
    TopAneuSegmentationDataset : Is used for listing the cropped vessel masks.
    read_type_values : Is used for reading the values present in one type mask.
    load_type_values : Is used for caching them for all scans.
    saccular_class : Is used for mapping them to the class.
    saccular_cases : Is used for collecting the kept masks and their labels.
    TopAneuDenseDataset : Is used for the dense input of the dense MAISI extraction.
"""
import glob
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import nibabel as nib
import numpy as np
from torch.utils.data import Dataset

from representation_learning.datasets.common import load_seg_xyz
from representation_learning.paths import cache_root

TASK_NAME = "topaneu_saccular"  # output root <paths.OUTPUT_ROOT>/topaneu_saccular/

NUM_CLASSES = 2  # saccular / non-saccular
SACCULAR = 1
NON_SACCULAR = (2, 3)  # dissecting, fusiform
EXPECTED_CLASS_COUNTS = (251, 43)  # saccular / non-saccular scans, checked by saccular_cases
# (X,Y,Z) size of every cropped 0.5 mm TopAneu segmentation (preprocessing/topaneu.py, the TopCoW crop
# size), checked against the NIfTI headers by DenseMaskDataset.
FULLRES_VOL_SIZE = (320, 320, 320)
TYPE_MASK_NUM_WORKERS = min(8, os.cpu_count() or 1)


def location_ids_from_dataset(cfg, basename: str) -> list:
    """Aneurysm location ids of a scan (may repeat; empty without aneurysm)."""
    label_json = os.path.join(cfg.data.topaneu_label_loc, basename.replace(".nii.gz", ".json"))
    if not os.path.exists(label_json):
        raise FileNotFoundError(f"Label metadata not found for sample {basename}: {label_json}")

    with open(label_json, "r") as f:
        return [int(location_id) for location_id in json.load(f)["locations"]]


def presence_label_from_dataset(cfg, basename: str) -> int:
    """1 if the scan has at least one aneurysm location, else 0."""
    return int(len(location_ids_from_dataset(cfg, basename)) > 0)


def _basename_parts(basename: str) -> list:
    """topaneu_<center>_<modality>_<id>[_<repeat>].nii.gz -> its "_"-separated parts."""
    parts = basename.replace(".nii.gz", "").split("_")
    if len(parts) not in (4, 5):
        raise ValueError(f"Unexpected TopAneu filename: {basename}")
    return parts


def patient_id_from_basename(basename: str) -> str:
    """Repeat scans of a patient carry a _1, _2, ... suffix: topaneu_center4_ct_008_1 -> topaneu_center4_ct_008."""
    return "_".join(_basename_parts(basename)[:4])


def patient_ids_from_file_list(file_list):
    return np.asarray([patient_id_from_basename(os.path.basename(p)) for p in file_list])


class TopAneuSegmentationDataset(Dataset):
    """Every scan of cfg.data.topaneu_isotropic_cropped (unsorted glob order: it defines the saved fold indices)."""

    def __init__(self, cfg):
        self.cfg = cfg
        folder_loc = cfg.data.topaneu_isotropic_cropped
        self.data = glob.glob(os.path.join(folder_loc, "*.nii.gz"))
        if len(self.data) == 0:
            raise RuntimeError(f"No TopAneu NIfTI files found in {folder_loc}.")

    def __len__(self):
        return len(self.data)


def read_type_values(type_mask_dir, basename):
    """Sorted values present in the type mask of a scan."""
    path = os.path.join(type_mask_dir, basename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Type mask not found for sample {basename}: {path}")
    return [int(value) for value in np.unique(np.asarray(nib.load(path).dataobj))]


def load_type_values(cfg, basenames):
    """{basename: values present in its type mask}, cached in <cache root>/type_values.json."""
    cache_path = os.path.join(cache_root(TASK_NAME), "type_values.json")
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            type_values = json.load(f)
        missing = [basename for basename in basenames if basename not in type_values]
        if missing:
            raise ValueError(f"{cache_path} lacks {len(missing)} scans, e.g. {missing[0]}; delete it to recompute.")
        return type_values
    read_values = partial(read_type_values, cfg.data.topaneu_type_mask_loc)
    with ProcessPoolExecutor(max_workers=TYPE_MASK_NUM_WORKERS) as executor:
        type_values = dict(zip(basenames, executor.map(read_values, basenames)))
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(type_values, f, indent=1)
    return type_values


def saccular_class(values):
    """0 saccular, 1 non-saccular, None for a scan without aneurysm voxels or with both kinds. Raises on a value outside 0-3."""
    unknown = sorted(set(values) - {0, SACCULAR, *NON_SACCULAR})
    if unknown:
        raise ValueError(f"Unknown type mask values {unknown}.")
    has_saccular = SACCULAR in values
    has_non_saccular = any(value in values for value in NON_SACCULAR)
    if has_saccular == has_non_saccular:
        return None
    return int(has_non_saccular)


def saccular_cases(cfg):
    """(mask paths, labels) of the kept scans, in the order of TopAneuSegmentationDataset."""
    all_paths = TopAneuSegmentationDataset(cfg).data
    type_values = load_type_values(cfg, [os.path.basename(path) for path in all_paths])
    mask_paths, labels = [], []
    for path in all_paths:
        basename = os.path.basename(path)
        has_type_voxels = any(value != 0 for value in type_values[basename])
        if has_type_voxels != bool(presence_label_from_dataset(cfg, basename)):
            raise ValueError(f"{basename}: type mask has aneurysm voxels = {has_type_voxels}, the location JSON disagrees.")
        label = saccular_class(type_values[basename])
        if label is not None:
            mask_paths.append(path)
            labels.append(label)
    labels = np.asarray(labels, dtype=np.int64)
    class_counts = tuple(int(count) for count in np.bincount(labels, minlength=NUM_CLASSES))
    if class_counts != EXPECTED_CLASS_COUNTS:
        raise ValueError(f"Expected {EXPECTED_CLASS_COUNTS} saccular / non-saccular scans, got {class_counts}.")
    return mask_paths, labels


class TopAneuDenseDataset(TopAneuSegmentationDataset):
    """Full-resolution dense occupancy input of the kept scans for the dense MAISI VAE baseline."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.data, self.labels = saccular_cases(cfg)

    def __getitem__(self, idx):
        sample = self.data[idx]
        return {
            "filename": os.path.basename(sample),
            "label": int(self.labels[idx]),
            "dense_input": load_seg_xyz(sample)[None, ],  # (1,X,Y,Z) binary occupancy grid
        }
