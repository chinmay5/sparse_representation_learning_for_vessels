"""
TopCoW preprocessing: CT CoW labels -> 0.5 mm isotropic binary (cfg.data.topcow_isotropic) -> foreground
crop + centred pad (cfg.data.topcow_isotropic_cropped).

Run from the repository root:
    python -m representation_learning.preprocessing.topcow
"""
import glob
import os

from environment_setup import load_config
from representation_learning.preprocessing.volume_ops import crop_and_pad_volumes, resample_files_to_isotropic

NATIVE_LABEL_SUBDIR = "TopCoW2024/labelsTr_ct"  # in cfg.raw_data_root
# Shared with topaneu.py; the largest TopCoW crop (with margin) is (Z,Y,X) = (103, 146, 159).
TARGET_ZYX = (320, 320, 320)
BBOX_MARGIN = 5  # Extra voxels around each foreground bbox before padding.


def convert_segmentation_to_isotropic(spacing=(0.5, 0.5, 0.5)) -> None:
    cfg = load_config()
    native_label_dir = os.path.join(cfg.raw_data_root, NATIVE_LABEL_SUBDIR)
    print(f"\n=== Processing folder: {native_label_dir} -> {cfg.data.topcow_isotropic} ===")
    nii_files = glob.glob(os.path.join(native_label_dir, "*.nii.gz"))
    resample_files_to_isotropic(nii_files, cfg.data.topcow_isotropic, output_prefix="", spacing=spacing)


def crop_and_pad_topcow_volumes(desired_volume_shape=TARGET_ZYX) -> None:
    cfg = load_config()
    crop_and_pad_volumes(
        isotropic_seg_dir=cfg.data.topcow_isotropic,
        output_cropped_dir=cfg.data.topcow_isotropic_cropped,
        target_zyx=desired_volume_shape,
        margin=BBOX_MARGIN,
    )


if __name__ == "__main__":
    convert_segmentation_to_isotropic(spacing=(0.5, 0.5, 0.5))
    crop_and_pad_topcow_volumes(desired_volume_shape=TARGET_ZYX)
