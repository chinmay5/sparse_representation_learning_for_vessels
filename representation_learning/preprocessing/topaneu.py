"""
TopAneu preprocessing. The input segmentation of a scan is the union of its vessel mask and its aneurysm mask
(type_masks; the vessel masks do not contain the aneurysm sac).

0. native-resolution binary union (vessel_masks > 0 or type_masks > 0), written to NATIVE_UNION_DIR with the vessel mask's header
1. 0.5 mm isotropic, nearest-neighbour resampling onto an axis-aligned (LPS) grid (cfg.data.topaneu_isotropic)
2. foreground crop + centred pad to TARGET_ZYX (cfg.data.topaneu_isotropic_cropped)

Every output folder is emptied of its *.nii.gz files before it is written, and the run fails if a scan is missing
in type_masks, if the vessel and type mask grids differ, or if a crop does not fit TARGET_ZYX.

Run from the repository root:
    python -m representation_learning.preprocessing.topaneu
"""
import glob
import os

import numpy as np
import SimpleITK as sitk

from environment_setup import load_config
from representation_learning.preprocessing.volume_ops import crop_and_pad_volumes, resample_files_to_isotropic

_cfg = load_config()
VESSEL_MASK_DIR = os.path.join(_cfg.raw_data_root, "TopAneu", "vessel_masks")
TYPE_MASK_DIR = _cfg.data.topaneu_type_mask_loc
NATIVE_UNION_DIR = os.path.join(_cfg.data_root, "isotropic_05", "topaneu_union_native")
# Shared with TopCoW (topcow.py); TARGET_ZYX minus 2 * BBOX_MARGIN must hold the largest union bbox.
TARGET_ZYX = (320, 320, 320)
BBOX_MARGIN = 5  # Extra voxels around each foreground bbox before padding.


def empty_folder(folder: str) -> None:
    """Delete every *.nii.gz in folder (printing each one) so that no file of an earlier run survives."""
    old_files = sorted(glob.glob(os.path.join(folder, "*.nii.gz")))
    print(f"\nEmptying {folder}: deleting {len(old_files)} *.nii.gz files")
    for f in old_files:
        print(f"[DELETE] {f}")
        os.remove(f)


def union_vessel_and_type_mask(vessel: sitk.Image, type_mask: sitk.Image, name: str) -> sitk.Image:
    """uint8 image of (vessel > 0) | (type_mask > 0) on the vessel mask's grid; raises if the two grids differ."""
    if vessel.GetSize() != type_mask.GetSize():
        raise ValueError(f"{name}: vessel size {vessel.GetSize()} != type mask size {type_mask.GetSize()}")
    for attribute in ("GetSpacing", "GetOrigin", "GetDirection"):
        vessel_values = np.array(getattr(vessel, attribute)())
        type_values = np.array(getattr(type_mask, attribute)())
        if not np.allclose(vessel_values, type_values, atol=1e-4):
            raise ValueError(f"{name}: vessel {attribute[3:]} {vessel_values} != type mask {type_values}")

    union = (sitk.GetArrayFromImage(vessel) > 0) | (sitk.GetArrayFromImage(type_mask) > 0)
    union_img = sitk.GetImageFromArray(union.astype(np.uint8))
    union_img.CopyInformation(vessel)
    return union_img


def build_native_union_masks(
    vessel_dir=VESSEL_MASK_DIR, type_dir=TYPE_MASK_DIR, output_dir=NATIVE_UNION_DIR
) -> None:
    vessel_files = sorted(glob.glob(os.path.join(vessel_dir, "*.nii.gz")))
    if not vessel_files:
        raise FileNotFoundError(f"No *.nii.gz in {vessel_dir}")
    print(f"\n=== Native union of {vessel_dir} and {type_dir} -> {output_dir} ===")
    empty_folder(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    for vessel_file in vessel_files:
        name = os.path.basename(vessel_file)
        type_file = os.path.join(type_dir, name)
        if not os.path.isfile(type_file):
            raise FileNotFoundError(f"{name} has no type mask: {type_file}")
        union_img = union_vessel_and_type_mask(sitk.ReadImage(vessel_file), sitk.ReadImage(type_file), name)
        sitk.WriteImage(union_img, os.path.join(output_dir, name), useCompression=True)
        print(f"[OK] {name} -> {output_dir}")


def convert_segmentation_to_isotropic(
    spacing=(0.5, 0.5, 0.5), native_dir=NATIVE_UNION_DIR, output_dir=None
) -> None:
    output_dir = load_config().data.topaneu_isotropic if output_dir is None else output_dir
    print(f"\n=== Processing folder: {native_dir} -> {output_dir} ===")
    nii_files = sorted(glob.glob(os.path.join(native_dir, "*.nii.gz")))
    if not nii_files:
        raise FileNotFoundError(f"No *.nii.gz in {native_dir}")
    empty_folder(output_dir)
    # Oblique scans are resampled onto the same axis-aligned grid so that orientation is not a spurious signal.
    resample_files_to_isotropic(nii_files, output_dir, output_prefix="", spacing=spacing, axis_aligned=True)


def crop_and_pad_topaneu_volumes(desired_volume_shape=TARGET_ZYX, isotropic_dir=None, output_dir=None) -> None:
    cfg = load_config()
    isotropic_dir = cfg.data.topaneu_isotropic if isotropic_dir is None else isotropic_dir
    output_dir = cfg.data.topaneu_isotropic_cropped if output_dir is None else output_dir
    empty_folder(output_dir)
    crop_and_pad_volumes(
        isotropic_seg_dir=isotropic_dir,
        output_cropped_dir=output_dir,
        target_zyx=desired_volume_shape,
        margin=BBOX_MARGIN,
    )
    # crop_and_pad_volumes skips (with a printout) a scan whose crop exceeds the target; every scan is required here.
    n_input = len(glob.glob(os.path.join(isotropic_dir, "*.nii.gz")))
    n_output = len(glob.glob(os.path.join(output_dir, "*.nii.gz")))
    if n_input != n_output:
        raise RuntimeError(f"{n_input - n_output} of {n_input} scans were skipped by the crop (larger than {desired_volume_shape})")


if __name__ == "__main__":
    build_native_union_masks()
    convert_segmentation_to_isotropic(spacing=(0.5, 0.5, 0.5))
    crop_and_pad_topaneu_volumes(desired_volume_shape=TARGET_ZYX)
