"""
SimpleITK / numpy helpers shared by the dataset builders: binarize, nearest-neighbour resampling to an
isotropic grid, and the foreground-bbox crop + centred pad to a fixed target shape.
"""
from __future__ import annotations

import glob
import os
from typing import Tuple

import SimpleITK as sitk
import numpy as np
from tqdm import tqdm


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


def resample_to_axis_aligned_nn(seg: sitk.Image, out_spacing=(0.5, 0.5, 0.5)) -> sitk.Image:
    """
    NN-resample onto an axis-aligned grid (identity direction, i.e. LPS) covering the full physical extent of seg,
    so that oblique scans all end up in the same orientation. Used for topaneu.py.
    """
    in_size = seg.GetSize()  # (x,y,z)

    # Physical positions of the 8 voxel-edge corners of the input grid.
    corners = np.array([
        seg.TransformContinuousIndexToPhysicalPoint((ix, iy, iz))
        for ix in (-0.5, in_size[0] - 0.5)
        for iy in (-0.5, in_size[1] - 0.5)
        for iz in (-0.5, in_size[2] - 0.5)
    ])
    phys_min = corners.min(axis=0)
    phys_max = corners.max(axis=0)

    spacing = np.array(out_spacing, dtype=float)
    new_size = [max(1, int(np.ceil(e))) for e in (phys_max - phys_min) / spacing]
    new_origin = tuple((phys_min + spacing / 2).tolist())  # centre of the first voxel

    resampler = sitk.ResampleImageFilter()
    resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    resampler.SetOutputSpacing(out_spacing)
    resampler.SetSize(new_size)
    resampler.SetOutputOrigin(new_origin)
    resampler.SetOutputDirection((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
    resampler.SetTransform(sitk.Transform())  # identity
    resampler.SetDefaultPixelValue(0)
    resampler.SetOutputPixelType(sitk.sitkUInt8)

    return resampler.Execute(seg)


def resample_files_to_isotropic(
    nii_files,
    output_folder: str,
    output_prefix: str,
    spacing=(0.5, 0.5, 0.5),
    axis_aligned: bool = False,
    native_spacing_fn=None,
) -> None:
    """
    Binarize (if needed) and NN-resample each file; writes `output_prefix + basename` into output_folder.
    axis_aligned=True resamples onto an identity-direction grid (resample_to_axis_aligned_nn) instead of keeping
    the input direction. native_spacing_fn (input path -> (sx, sy, sz) in mm) overrides the header spacing of each
    file before binarising / resampling, for datasets whose NIfTI headers carry the wrong spacing.
    """
    os.makedirs(output_folder, exist_ok=True)

    for f in nii_files:
        seg = sitk.ReadImage(str(f))
        if native_spacing_fn is not None:
            seg.SetSpacing(native_spacing_fn(f))

        # (b) Convert to binary if not already
        if not is_binary_sitk(seg):
            seg = binarize(seg)
        else:
            seg = sitk.Cast(seg, sitk.sitkUInt8)

        # (c) Resample to 0.5mm isotropic using NN
        if axis_aligned:
            seg_res = resample_to_axis_aligned_nn(seg, out_spacing=spacing)
        else:
            seg_res = resample_to_isotropic_nn(seg, out_spacing=spacing)

        # Make sure to use the basename only so that we do not overwrite the original file.
        filename = os.path.join(output_folder, output_prefix + os.path.basename(f))
        sitk.WriteImage(seg_res, filename, useCompression=True)
        print(f"[OK] {f} -> {filename} | in_spacing={seg.GetSpacing()} out_spacing={seg_res.GetSpacing()}")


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


def crop_and_pad_volumes(
    isotropic_seg_dir: str,
    output_cropped_dir: str,
    target_zyx: Tuple[int, int, int],
    margin: int = 5,
) -> None:
    """Foreground bbox (+ margin voxels) crop and centred zero-pad to target_zyx for every file in a folder."""
    os.makedirs(output_cropped_dir, exist_ok=True)
    valid_files = glob.glob(os.path.join(isotropic_seg_dir, "*.nii.gz"))

    skipped_files = []
    for f in tqdm(valid_files):
        img = sitk.ReadImage(str(f))
        arr = sitk.GetArrayFromImage(img)  # (z,y,x)
        bb = bbox_zyx(arr)
        if bb is None:
            raise ValueError(f" No foreground found in {os.path.basename(f)}")
        bbm = expand_bbox(bb, arr.shape, margin)
        (z0, z1), (y0, y1), (x0, x1) = bbm

        cropped = crop_arr(arr, bbm)

        # Ensure binary (if needed)
        cropped = (cropped > 0).astype(np.uint8)
        if any(cropped.shape[i] > target_zyx[i] for i in range(3)):
            print(
                f"\nSkipping {os.path.basename(f)}: crop bigger than target => crop={cropped.shape} target={target_zyx}\n"
            )
            skipped_files.append(f)
            continue

        padded, pad_before_zyx = pad_to_target_centered(cropped, target_zyx)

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
