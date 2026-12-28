"""
Per-case metrics between a predicted and a ground-truth binary 3D mask.

All functions accept arrays of any dtype; non-zero voxels are foreground.
Both masks must share the same array shape and axis order; `spacing` is given
in that same axis order (mm per voxel).

Edge-case conventions (identical for every metric):
  - both masks empty      -> perfect score (Dice/clDice 1.0, HD95 0.0)
  - exactly one mask empty -> worst score (Dice/clDice 0.0, HD95 inf)
"""

from typing import Dict, Sequence, Tuple

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.measure import euler_number, label
from skimage.morphology import skeletonize


def crop_to_shared_foreground(
    pred: np.ndarray,
    gt: np.ndarray,
    margin: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Crop both masks to the bounding box of their union (+ `margin` voxels).

    None of the metrics below depend on background voxels outside this box,
    so cropping only saves time and memory.
    """
    pred = np.asarray(pred) > 0
    gt = np.asarray(gt) > 0
    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch: pred {pred.shape} vs gt {gt.shape}")
    union = pred | gt
    occupied_axes = [
        np.flatnonzero(np.any(union, axis=tuple(j for j in range(3) if j != axis)))
        for axis in range(3)
    ]
    if any(indices.size == 0 for indices in occupied_axes):
        return pred[:1, :1, :1], gt[:1, :1, :1]
    slices = tuple(
        slice(max(0, int(indices[0]) - margin), min(pred.shape[axis], int(indices[-1]) + margin + 1))
        for axis, indices in enumerate(occupied_axes)
    )
    return pred[slices], gt[slices]


def dice_score(pred: np.ndarray, gt: np.ndarray) -> float:
    pred = np.asarray(pred) > 0
    gt = np.asarray(gt) > 0
    denom = int(np.count_nonzero(pred)) + int(np.count_nonzero(gt))
    if denom == 0:
        return 1.0
    return float(2.0 * np.count_nonzero(pred & gt) / denom)


def cldice_score(pred: np.ndarray, gt: np.ndarray) -> float:
    """
    clDice (Shit et al., CVPR 2021):
      Tprec = |S(pred) ∩ gt| / |S(pred)|,  Tsens = |S(gt) ∩ pred| / |S(gt)|
      clDice = 2 Tprec Tsens / (Tprec + Tsens)
    """
    pred, gt = crop_to_shared_foreground(pred, gt)
    pred_skel = skeletonize(pred)
    gt_skel = skeletonize(gt)
    pred_skel_sum = int(np.count_nonzero(pred_skel))
    gt_skel_sum = int(np.count_nonzero(gt_skel))
    if pred_skel_sum == 0 and gt_skel_sum == 0:
        return 1.0
    tprec = np.count_nonzero(pred_skel & gt) / max(pred_skel_sum, 1)
    tsens = np.count_nonzero(gt_skel & pred) / max(gt_skel_sum, 1)
    if tprec + tsens == 0:
        return 0.0
    return float(2.0 * tprec * tsens / (tprec + tsens))


def betti_numbers(img: np.ndarray) -> Tuple[int, int, int]:
    """
    Betti numbers (b0, b1, b2) of a 3D binary image via the Euler characteristic:
        Euler = b0 - b1 + b2  =>  b1 = b0 + b2 - Euler

    Connectivity: foreground 26-connected, background 6-connected.
    Code prototyped by Martin Menten, Suprosanna Shit and Johannes C. Paetzold.
    """
    img = np.squeeze(np.asarray(img))
    if img.ndim != 3:
        raise ValueError(f"Expected a 3D image, got shape {img.shape}")
    # Padding with background is required to count cavities and the outside component correctly.
    padded = np.pad(img > 0, pad_width=1)
    _, b0 = label(padded, return_num=True, connectivity=3)
    euler_char = euler_number(padded, connectivity=3)
    _, b2 = label(~padded, return_num=True, connectivity=1)
    b2 -= 1  # remove the outside background component
    b1 = b0 + b2 - euler_char
    return int(b0), int(b1), int(b2)


def betti_errors(pred: np.ndarray, gt: np.ndarray) -> Tuple[int, int]:
    """Absolute Betti-0 and Betti-1 errors."""
    pred, gt = crop_to_shared_foreground(pred, gt)
    b0_pred, b1_pred, _ = betti_numbers(pred)
    b0_gt, b1_gt, _ = betti_numbers(gt)
    return abs(b0_pred - b0_gt), abs(b1_pred - b1_gt)


def _surface_coords(mask: np.ndarray) -> np.ndarray:
    """Foreground voxels with at least one 6-connected background neighbour."""
    eroded = ndimage.binary_erosion(mask, structure=ndimage.generate_binary_structure(3, 1))
    return np.argwhere(mask & ~eroded)


def hd95(pred: np.ndarray, gt: np.ndarray, spacing: Sequence[float] = (0.5, 0.5, 0.5)) -> float:
    """
    95th percentile of the pooled symmetric surface distances, in mm
    (same definition as medpy.metric.binary.hd95).
    """
    pred, gt = crop_to_shared_foreground(pred, gt)
    pred_empty, gt_empty = not pred.any(), not gt.any()
    if pred_empty and gt_empty:
        return 0.0
    if pred_empty or gt_empty:
        return float("inf")
    spacing = np.asarray(spacing, dtype=np.float64)
    pred_surface = _surface_coords(pred) * spacing
    gt_surface = _surface_coords(gt) * spacing
    pred_to_gt, _ = cKDTree(gt_surface).query(pred_surface)
    gt_to_pred, _ = cKDTree(pred_surface).query(gt_surface)
    return float(np.percentile(np.concatenate([pred_to_gt, gt_to_pred]), 95))


def compute_case_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    spacing: Sequence[float] = (0.5, 0.5, 0.5),
    include_hd95: bool = True,
) -> Dict[str, float]:
    """Dice, clDice, Betti-0/1 errors and (optionally) HD95 for one case."""
    pred, gt = crop_to_shared_foreground(pred, gt)
    betti0_err, betti1_err = betti_errors(pred, gt)
    metrics = {
        "dice": dice_score(pred, gt),
        "cl_dice": cldice_score(pred, gt),
        "betti0_err": float(betti0_err),
        "betti1_err": float(betti1_err),
    }
    if include_hd95:
        metrics["hd95"] = hd95(pred, gt, spacing=spacing)
    return metrics
