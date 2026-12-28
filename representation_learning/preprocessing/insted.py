"""
INSTED preprocessing: vesselFM predictions -> 0.5 mm isotropic (cfg.data.aneur_isotropic, files prefixed
with "aneur_") -> foreground crop + centred pad (cfg.data.aneur_isotropic_cropped).

Run from the repository root:
    python -m representation_learning.preprocessing.insted
"""
import glob
import os

from environment_setup import load_config
from representation_learning.preprocessing.volume_ops import crop_and_pad_volumes, resample_files_to_isotropic

NATIVE_PRED_SUBDIR = "INSTED2024/vesselfm"  # in cfg.raw_data_root
DATASET_PREFIX = "aneur"
TARGET_ZYX = (640, 640, 832)  # Figure it out on your own based on the extents of the isotropic volumes.
BBOX_MARGIN = 5  # Extra voxels around each foreground bbox before padding.


def convert_segmentation_to_isotropic(spacing=(0.5, 0.5, 0.5)) -> None:
    cfg = load_config()
    native_pred_dir = os.path.join(cfg.raw_data_root, NATIVE_PRED_SUBDIR)
    print(f"\n=== Processing folder: {native_pred_dir} -> {cfg.data.aneur_isotropic} ===")
    nii_files = glob.glob(os.path.join(native_pred_dir, "*.nii.gz"))
    # We filter to keep only prediction files
    nii_files = [x for x in nii_files if "pred" in os.path.basename(x).lower()]
    # Adding the dataset prefix to avoid name clashes across datasets.
    resample_files_to_isotropic(nii_files, cfg.data.aneur_isotropic, output_prefix=f"{DATASET_PREFIX}_", spacing=spacing)


def crop_and_pad_insted_volumes(desired_volume_shape=TARGET_ZYX) -> None:
    cfg = load_config()
    crop_and_pad_volumes(
        isotropic_seg_dir=cfg.data.aneur_isotropic,
        output_cropped_dir=cfg.data.aneur_isotropic_cropped,
        target_zyx=desired_volume_shape,
        margin=BBOX_MARGIN,
    )


if __name__ == "__main__":
    convert_segmentation_to_isotropic(spacing=(0.5, 0.5, 0.5))
    crop_and_pad_insted_volumes(desired_volume_shape=TARGET_ZYX)
