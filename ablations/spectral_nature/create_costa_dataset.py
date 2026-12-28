import glob
import os
import SimpleITK as sitk
import numpy as np
from tqdm import tqdm

from environment_setup import load_config


def analyze_sample_shapes(costa_loc):
    nii_files = glob.glob(os.path.join(costa_loc, "*.nii.gz"))
    # Let us check the shapes of the different samples and their resolutions
    resolution_list = []
    shape_list = []
    for f in nii_files:
        seg = sitk.ReadImage(str(f))
        resolution_list.append(seg.GetSpacing())
        shape_list.append(seg.GetSize())
    # Find the minimum value of the resolution in each dimension
    numpy_arr = np.asarray(resolution_list)
    min_resolution = np.min(numpy_arr, axis=0)
    # Similary for the shapes
    shapes = np.asarray(shape_list)
    shapes_max = np.max(shapes, axis=0)
    shapes_min = np.min(shapes, axis=0)
    print("Minimum resolution: ", min_resolution)
    print("Maximum shape: ", shapes_max)
    print("Minimum shape: ", shapes_min)
    return min_resolution, shapes_max, shapes_min


def convert_to_new_res(simple_itk_scan_obj, target_resolution):
    # Get the current resolution and shape
    current_resolution = simple_itk_scan_obj.GetSpacing()
    current_shape = simple_itk_scan_obj.GetSize()
    # Calculate the new shape based on the target resolution
    new_shape = [
        round(current_shape[i] * (current_resolution[i] / target_resolution[i]))
        for i in range(3)
    ]
    # Resample the segmentation to the new shape and resolution using Nearest Neighbor interpolation
    resampled_image = sitk.Resample(
        simple_itk_scan_obj,
        new_shape,
        sitk.Transform(),
        sitk.sitkNearestNeighbor,
        simple_itk_scan_obj.GetOrigin(),
        target_resolution,
        simple_itk_scan_obj.GetDirection(),
        0,  # Default pixel value for areas outside the original image
        simple_itk_scan_obj.GetPixelID(),
    )
    return resampled_image


def center_crop_to_shape(simple_itk_scan_obj, target_shape):
    current_shape = simple_itk_scan_obj.GetSize()
    target_shape = [int(v) for v in target_shape]
    if any(current_shape[i] < target_shape[i] for i in range(3)):
        raise ValueError(
            f"Cannot center-crop image of shape {current_shape} to larger target shape {target_shape}."
        )

    start_index = [
        (current_shape[i] - target_shape[i]) // 2
        for i in range(3)
    ]
    return sitk.RegionOfInterest(simple_itk_scan_obj, target_shape, start_index)


def convert_all_scans(source_folder_loc, target_folder_loc, target_resolution):
    nii_files = glob.glob(os.path.join(source_folder_loc, "*.nii.gz"))
    for f in tqdm(nii_files, desc="Resampling scans"):
        seg = sitk.ReadImage(str(f))
        resampled_seg = convert_to_new_res(seg, target_resolution)
        # Save the resampled segmentation
        output_path = os.path.join(target_folder_loc, "resampled_" + os.path.basename(f))
        sitk.WriteImage(resampled_seg, output_path)


def center_crop_all_scans(source_folder_loc, target_folder_loc, target_shape):
    nii_files = glob.glob(os.path.join(source_folder_loc, "*.nii.gz"))
    for f in tqdm(nii_files, desc="Center-cropping scans"):
        seg = sitk.ReadImage(str(f))
        try:
            cropped_seg = center_crop_to_shape(seg, target_shape)
        except ValueError as exc:
            print(f"Skipping {os.path.basename(f)}: {exc}")
            continue
        output_path = os.path.join(target_folder_loc, "cropped_" + os.path.basename(f))
        sitk.WriteImage(cropped_seg, output_path)

if __name__ == "__main__":
    cfg = load_config()
    costa_loc = os.path.join(cfg.raw_data_root, "COSTA/labels")
    # analyze_sample_shapes(costa_loc)
    target_resolution = (0.5, 0.5, 0.5)
    crop_shape = (128, 128, 128)
    costa_resampled_vols = os.path.join(cfg.data_root, "isotropic_05/costa_resampled")
    os.makedirs(costa_resampled_vols, exist_ok=True)
    convert_all_scans(costa_loc, costa_resampled_vols, target_resolution)
    costa_padded_vols = cfg.ablation.costa_crop_loc
    os.makedirs(costa_padded_vols, exist_ok=True)
    center_crop_all_scans(costa_resampled_vols, costa_padded_vols, crop_shape)
