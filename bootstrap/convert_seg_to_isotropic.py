#!/usr/bin/env python3
from __future__ import annotations

import glob
import os
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import SimpleITK as sitk
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

from environment_setup import load_config


def is_binary_sitk(img: sitk.Image0) -> bool:
    """
    Heuristic: check whether the label values are a subset of {0,1}.
    To avoid huge memory use, we optionally downsample the check.
    """
    arr = sitk.GetArrayViewFromImage(img)  # z,y,x view
    nvox = arr.size
    if nvox == 0:
        raise ValueError("Empty image provided for binary check.")

    uniq = set(map(int, set(arr.flatten().tolist())))
    return uniq.issubset({0, 1})


def binarize(img: sitk.Image) -> sitk.Image:
    # Anything > 0 becomes 1, else 0 (uint8, spatial metadata preserved)
    return img > 0


def resample_to_isotropic_nn(seg: sitk.Image, out_spacing=(0.5, 0.5, 0.5)) -> sitk.Image:
    in_spacing = seg.GetSpacing()
    in_size = seg.GetSize()  # (x,y,z)

    # new_size = old_size * old_spacing / new_spacing
    new_size = [
        int(round(in_size[i] * (in_spacing[i] / out_spacing[i])))
        for i in range(3)
    ]
    # avoid zeros
    new_size = [max(1, s) for s in new_size]

    resampler = sitk.ResampleImageFilter()
    resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    resampler.SetOutputSpacing(out_spacing)
    resampler.SetSize(new_size)
    resampler.SetOutputOrigin(seg.GetOrigin())
    resampler.SetOutputDirection(seg.GetDirection())
    resampler.SetTransform(sitk.Transform())  # identity
    resampler.SetDefaultPixelValue(0)
    resampler.SetOutputPixelType(sitk.sitkUInt8)

    out = resampler.Execute(seg)
    return out


def process_folder(input_folder: Path, output_folder: Path, dataset_prefix: str, spacing=(0.5, 0.5, 0.5)) -> None:
    output_folder.mkdir(parents=True, exist_ok=True)

    # We can do a glob
    nii_files = glob.glob(os.path.join(input_folder, "*.nii")) + \
        glob.glob(os.path.join(input_folder, "*.nii.gz"))

    for f in nii_files:
        seg = sitk.ReadImage(str(f))

        # (b) Convert to binary if not already
        if not is_binary_sitk(seg):
            seg = binarize(seg)
        else:
            seg = sitk.Cast(seg, sitk.sitkUInt8)

        # (c) Resample to 0.5mm isotropic using NN
        seg_res = resample_to_isotropic_nn(seg, out_spacing=spacing)

        # (d) Save ensuring .nii.gz extension
        if f.endswith(".nii.gz"):
            out_name = f
        elif f.endswith(".nii"):
            out_name = f"{os.path.splitext(f)[0]}.nii.gz"
        else:
            out_name = f"{f}.nii.gz"
        # Make sure to use the basename only so that we do not overwrite the original file.
        # Adding the dataset prefix to avoid name clashes across datasets.
        filename = os.path.join(output_folder, f"{dataset_prefix}_" + os.path.basename(out_name))
        sitk.WriteImage(seg_res, filename, useCompression=True)
        print(f"[OK] {f} -> {filename} | in_spacing={seg.GetSpacing()} out_spacing={seg_res.GetSpacing()}")


def convert_segmentation_to_isotropic(spacing=(0.5, 0.5, 0.5)) -> None:
    cfg = load_config()
    seg_folders_dict = {
        "atm": os.path.join(cfg.raw_data_root, "ATM2022/labelsTr"),
        "aiib": os.path.join(cfg.raw_data_root, "AIIB2023/gt"),
        "aeropath": os.path.join(cfg.raw_data_root, "AeroPath/gt"),
        "costa": os.path.join(cfg.raw_data_root, "COSTA/labels"),
        "hipas": os.path.join(cfg.raw_data_root, "HiPaS/annotation/artery/nifti"),
        "parse": os.path.join(cfg.raw_data_root, "PARSE2022/train/gt"),
        "pulmonary_av": os.path.join(cfg.raw_data_root, "Pulmonary_AV/gt")
    }

    output_root = Path(cfg.data.processed_dir_isotropic)
    output_root.mkdir(parents=True, exist_ok=True)

    for dataset_prefix, folder in seg_folders_dict.items():
        print(f"\n=== Processing folder: {folder} -> {output_root} ===")
        process_folder(input_folder=folder, output_folder=output_root, dataset_prefix=dataset_prefix, spacing=spacing)

################################################
# Once we have preprocessed isotropic data, we can use the
# largest foreground bounds to crop all volumes to a common shape.
################################################

def round_up_to_multiple(n: int, mult: int) -> int:
    if mult <= 1:
        return int(n)
    return int(((n + mult - 1) // mult) * mult)


def bbox_zyx(arr: np.ndarray) -> Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]] | None:
    """
    Returns bounding box for foreground (arr>0) as ((z0,z1),(y0,y1),(x0,x1)), inclusive.
    If no foreground, returns None.
    """
    fg = np.argwhere(arr > 0)
    if fg.size == 0:
        return None
    z0, y0, x0 = fg.min(axis=0)
    z1, y1, x1 = fg.max(axis=0)
    return (int(z0), int(z1)), (int(y0), int(y1)), (int(x0), int(x1))


def expand_bbox(
    bb: Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]],
    shape_zyx: Tuple[int, int, int],
    margin: int,
) -> Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]:
    (z0, z1), (y0, y1), (x0, x1) = bb
    Z, Y, X = shape_zyx
    z0e = max(0, z0 - margin)
    y0e = max(0, y0 - margin)
    x0e = max(0, x0 - margin)
    z1e = min(Z - 1, z1 + margin)
    y1e = min(Y - 1, y1 + margin)
    x1e = min(X - 1, x1 + margin)
    return (z0e, z1e), (y0e, y1e), (x0e, x1e)


def crop_arr(arr: np.ndarray, bb: Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]) -> np.ndarray:
    (z0, z1), (y0, y1), (x0, x1) = bb
    return arr[z0 : z1 + 1, y0 : y1 + 1, x0 : x1 + 1]


def pad_to_target_centered(
    arr: np.ndarray,
    target_zyx: Tuple[int, int, int],
) -> Tuple[np.ndarray, Tuple[int, int, int]]:
    """
    Pads arr (zyx) with zeros to reach target_zyx.
    Returns (padded_arr, pad_before_zyx).
    """
    tz, ty, tx = target_zyx
    z, y, x = arr.shape

    if z > tz or y > ty or x > tx:
        raise ValueError(f"Crop is larger than target: crop={arr.shape} target={target_zyx}")

    padz = tz - z
    pady = ty - y
    padx = tx - x

    # center padding (extra voxel goes to "after")
    zb = padz // 2
    yb = pady // 2
    xb = padx // 2
    za = padz - zb
    ya = pady - yb
    xa = padx - xb

    padded = np.pad(arr, ((zb, za), (yb, ya), (xb, xa)), mode="constant", constant_values=0)
    return padded, (zb, yb, xb)


def choose_target_size(
    max_extent_zyx: Tuple[int, int, int],
    multiple: int,
) -> Tuple[int, int, int]:
    """
    Decide final target size (Z,Y,X), rounded up to 'multiple'.
    If extents are similar enough, make it a cube.
    Otherwise, round each axis independently to avoid excessive padding.
    """
    z, y, x = max_extent_zyx
    return (
        round_up_to_multiple(int(np.ceil(z)), multiple),
        round_up_to_multiple(int(np.ceil(y)), multiple),
        round_up_to_multiple(int(np.ceil(x)), multiple),
    )


def write_like(
    reference_img: sitk.Image,
    out_arr_zyx: np.ndarray,
    crop_start_xyz: Tuple[int, int, int],
    pad_before_zyx: Tuple[int, int, int],
    out_path: str,
) -> None:
    """
    Create a SITK image from out_arr_zyx and preserve spacing/direction.
    Update origin to account for cropping and padding.
    """
    # reference uses (x,y,z) indexing; array is (z,y,x)
    out_img = sitk.GetImageFromArray(out_arr_zyx.astype(np.uint8), isVector=False)
    out_img.SetSpacing(reference_img.GetSpacing())
    out_img.SetDirection(reference_img.GetDirection())

    # origin handling:
    # 1) crop_start_xyz shifts origin to physical point of that index
    crop_origin = reference_img.TransformIndexToPhysicalPoint(tuple(map(int, crop_start_xyz)))

    # 2) padding "before" shifts origin backwards along axes
    spacing = np.array(reference_img.GetSpacing(), dtype=float)  # (sx,sy,sz)
    direction = np.array(reference_img.GetDirection(), dtype=float).reshape(3, 3)  # maps index->physical
    pad_before_xyz = np.array([pad_before_zyx[2], pad_before_zyx[1], pad_before_zyx[0]], dtype=float)
    shift_phys = direction @ (pad_before_xyz * spacing)

    new_origin = tuple((np.array(crop_origin) - shift_phys).tolist())
    out_img.SetOrigin(new_origin)

    sitk.WriteImage(out_img, out_path, useCompression=True)

##################################################################
# Visualization of bounding-box extents per dataset
##################################################################
# Utility function to extract dataset name from filename
def dataset_name_from_file(filename: str) -> str:
    base = os.path.basename(filename)
    return base.split("_")[0]


def plot_bbox_extent_per_dataset(
    bbox_extents: List[Tuple[str, Tuple[int, int, int]]],
    output_path: str | None = None,
) -> None:
    grouped: Dict[str, Dict[str, List[int]]] = defaultdict(lambda: {"x": [], "y": [], "z": []})
    for fname, (z_extent, y_extent, x_extent) in bbox_extents:
        ds_name = dataset_name_from_file(fname)
        grouped[ds_name]["x"].append(int(x_extent))
        grouped[ds_name]["y"].append(int(y_extent))
        grouped[ds_name]["z"].append(int(z_extent))

    datasets = sorted(grouped.keys())
    fig_width = max(9, 2.5 * len(datasets))
    fig, axes = plt.subplots(1, 3, figsize=(fig_width, 5), sharey=False)
    dims = ["x", "y", "z"]
    titles = ["X extent", "Y extent", "Z extent"]

    for ax, dim, title in zip(axes, dims, titles):
        data = [grouped[ds][dim] for ds in datasets]
        ax.boxplot(data, labels=datasets, patch_artist=True)
        ax.set_title(title)
        ax.set_xlabel("Dataset")
        ax.set_ylabel("Voxels")
        ax.tick_params(axis="x", rotation=45)
        ax.grid(True, linestyle="--", alpha=0.3)

    fig.suptitle("Foreground bounding-box extents per dataset", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# The function doing the cropping and padding after isotropic conversion.
def crop_and_pad_volumes(desired_volume_shape: Tuple[int, int, int] | None = None) -> None:
    cfg = load_config()
    MARGIN = 5  # Extra voxels around each foreground bbox before padding.
    multiple_base = 64 # Base multiple for target size rounding.
    isotropic_seg_dir = cfg.data.processed_dir_isotropic
    output_cropped_dir = cfg.data.processed_dir_isotropic_cropped 
    os.makedirs(output_cropped_dir, exist_ok=True)
    if desired_volume_shape is None:
        files = glob.glob(os.path.join(isotropic_seg_dir, "*.nii.gz"))
        if not files:
            raise RuntimeError(f"No .nii.gz files found under: {isotropic_seg_dir}")

        # Pass 1: compute per-file extents and max extent (with margin)
        extents = []
        valid_files = []
        for f in tqdm(files):
            img = sitk.ReadImage(str(f))
            arr = sitk.GetArrayFromImage(img)  # (z,y,x)

            bb = bbox_zyx(arr)
            if bb is None:
                raise ValueError(f" No foreground found in {os.path.basename(f)}")

            # Expand bbox by margin but clamp to image
            
            bbm = expand_bbox(bb, arr.shape, MARGIN)
            (z0, z1), (y0, y1), (x0, x1) = bbm
            extent_zyx = (z1 - z0 + 1, y1 - y0 + 1, x1 - x0 + 1)

            extents.append((f, extent_zyx)) # Store the file along with its extent
            valid_files.append(f)

        if not valid_files:
            raise RuntimeError("All files had empty foreground; nothing to process.")

        # Get the max extent and filename across all files
        max_ind_extent, biggest_file, ind_extent = (0, 0, 0), None, []
        for fname, extent in extents:
            ind_extent.append(extent)
            if extent > max_ind_extent:
                max_ind_extent = extent
                biggest_file = fname
        print(f"Largest extent found in file: {biggest_file} with extent (Z,Y,X): {max_ind_extent}")
        # However, we need the max extent separately.
        max_extent = tuple(np.max(np.array(ind_extent), axis=0).tolist())
        # Choose target size (already includes margin via expanded extents)
        target_zyx = choose_target_size(
            max_extent_zyx=max_extent,
            multiple=multiple_base,
        )

        print("\n=== Dataset sizing summary ===")
        print(f"Files considered: {len(valid_files)} / {len(files)}")
        print(f"Max foreground extent (+margin, clamped per-volume): Z,Y,X = {max_extent}")
        print(f"Selected FINAL target size (Z,Y,X): {target_zyx}")
        print("==============================\n")
        boxplot_path = os.path.join(output_cropped_dir, "bbox_extent_boxplots.png")
        plot_bbox_extent_per_dataset(extents, boxplot_path)
        print(f"Saved bounding-box extent plot to: {boxplot_path}")
    else:
        print("Using provided desired_volume_shape for cropping and padding.")
        target_zyx = desired_volume_shape
        valid_files = glob.glob(os.path.join(isotropic_seg_dir, "*.nii.gz"))

    # Pass 2: crop + pad each file and save
    skipped_files = []
    for f in tqdm(valid_files):
        img = sitk.ReadImage(str(f))
        arr = sitk.GetArrayFromImage(img)  # (z,y,x)
        bb = bbox_zyx(arr)
        if bb is None:
            raise ValueError(f" No foreground found in {os.path.basename(f)}")
        bbm = expand_bbox(bb, arr.shape, MARGIN)
        (z0, z1), (y0, y1), (x0, x1) = bbm

        cropped = crop_arr(arr, bbm)

        # Ensure binary (if needed)
        cropped = (cropped > 0).astype(np.uint8)
        # If the cropped volume is larger than target, this will raise an error.
        if any(cropped.shape[i] > target_zyx[i] for i in range(3)):
            print(
                f"\nSkipping {os.path.basename(f)}: crop bigger than target => crop={cropped.shape} target={target_zyx}\n"
            )
            skipped_files.append(f)
            continue

        padded, pad_before_zyx = pad_to_target_centered(cropped, target_zyx)

        # Output path: preserve relative layout; force .nii.gz extension
        output_filename = os.path.join(output_cropped_dir, os.path.basename(f))

        # Crop start index in xyz (SITK index order)
        crop_start_xyz = (x0, y0, z0)

        write_like(
            reference_img=img,
            out_arr_zyx=padded,
            crop_start_xyz=crop_start_xyz,
            pad_before_zyx=pad_before_zyx,
            out_path=output_filename,
        )

        print(f"[OK] {os.path.basename(f)} -> {output_filename} | crop={cropped.shape} pad_before(Z,Y,X)={pad_before_zyx} target={target_zyx}")


    if skipped_files:
        print("\nSkipped files due to crop size larger than target:")
        for sf in skipped_files:
            print(f" - {os.path.basename(sf)}")
        print()

if __name__ == "__main__":
    convert_segmentation_to_isotropic(spacing=(0.5, 0.5, 0.5))
    crop_and_pad_volumes(desired_volume_shape=None)  # Figure it out on your own based on the extents of the isotropic volumes.
