"""Simple distributional vessel metrics for real and generated masks."""

from __future__ import annotations

import csv
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
from scipy import ndimage, stats
from skimage.morphology import skeletonize
from tqdm import tqdm

from metrics.volumes import dense_cropped_mask

FEATURES = ("branch_length_mm", "tortuosity", "curvature_rad_per_mm", "radius_mm")

# Branch centrelines are resampled to RESAMPLE_STEP_MM and Gaussian-smoothed with
# SMOOTHING_SIGMA_MM before measuring length, tortuosity and curvature. Without this,
# voxel staircase steps dominate: a straight oblique tube measured 0.98 rad/mm instead of 0
# and tortuosity 1.10 instead of 1. With sigma = 1.5 mm, synthetic tubes give
# 0.03 rad/mm (straight, true 0), 0.113 (helix, true 0.110) and 0.065 (arc, true 0.067).
SMOOTHING_SIGMA_MM = 1.5
RESAMPLE_STEP_MM = 0.5

OFFSETS = [
    (i, j, k)
    for i in (-1, 0, 1)
    for j in (-1, 0, 1)
    for k in (-1, 0, 1)
    if (i, j, k) != (0, 0, 0)
]


def _neighbors(point, skeleton_set):
    return [
        tuple(point[d] + offset[d] for d in range(3))
        for offset in OFFSETS
        if tuple(point[d] + offset[d] for d in range(3)) in skeleton_set
    ]


def _extract_branches(skeleton: np.ndarray) -> List[List[Tuple[int, int, int]]]:
    """Return paths between skeleton endpoints and junctions."""
    points = {tuple(p) for p in np.argwhere(skeleton)}
    degree = {point: len(_neighbors(point, points)) for point in points}
    terminals = {point for point, value in degree.items() if value != 2}
    visited = set()
    branches = []

    for start in terminals:
        for nxt in _neighbors(start, points):
            step = frozenset((start, nxt))
            if step in visited:
                continue
            path = [start, nxt]
            visited.add(step)
            previous, current = start, nxt

            while current not in terminals:
                candidates = [p for p in _neighbors(current, points) if p != previous]
                if not candidates:
                    break
                following = candidates[0]
                visited.add(frozenset((current, following)))
                path.append(following)
                previous, current = current, following

            if len(path) >= 3:
                branches.append(path)
    return branches


def _smooth_centreline(xyz: np.ndarray) -> np.ndarray:
    """Resample a polyline (mm) to uniform arc length and Gaussian-smooth it along the path."""
    step_lengths = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(step_lengths)])
    n = max(int(np.ceil(arc[-1] / RESAMPLE_STEP_MM)) + 1, 2)
    arc_new = np.linspace(0.0, arc[-1], n)
    resampled = np.stack([np.interp(arc_new, arc, xyz[:, d]) for d in range(3)], axis=1)
    spacing = arc[-1] / (n - 1)
    if spacing <= 0:
        return resampled
    return ndimage.gaussian_filter1d(resampled, SMOOTHING_SIGMA_MM / spacing, axis=0, mode="nearest")


def _path_metrics(
    path: Sequence[Tuple[int, int, int]],
    spacing: np.ndarray,
) -> Tuple[float, float, float]:
    xyz = _smooth_centreline(np.asarray(path, dtype=float) * spacing)
    vectors = np.diff(xyz, axis=0)
    step_lengths = np.linalg.norm(vectors, axis=1)
    length = float(step_lengths.sum())
    chord = float(np.linalg.norm(xyz[-1] - xyz[0]))
    tortuosity = length / chord if chord > 0 else np.nan

    unit = vectors / np.maximum(step_lengths[:, None], 1e-12)
    turning_angles = np.arccos(np.clip(np.sum(unit[:-1] * unit[1:], axis=1), -1, 1))
    mean_curvature = float(turning_angles.sum() / length) if length > 0 else np.nan
    return length, tortuosity, mean_curvature


def extract_vessel_distributions(rep, voxel_spacing_mm: Sequence[float]) -> Dict[str, List[float]]:
    mask, lo = dense_cropped_mask(rep)
    if rep.skeleton_coords is not None:
        skeleton = np.zeros_like(mask)
        skeleton[tuple((np.asarray(rep.skeleton_coords, dtype=np.int64) - lo).T)] = True
    else:
        skeleton = skeletonize(mask)
    spacing = np.asarray(voxel_spacing_mm, dtype=float)
    radius_map = ndimage.distance_transform_edt(mask, sampling=spacing)

    output = {
        "branch_length_mm": [],
        "tortuosity": [],
        "curvature_rad_per_mm": [],
        "radius_mm": radius_map[skeleton].astype(float).tolist(),
    }
    for path in _extract_branches(skeleton):
        length, tortuosity, curvature = _path_metrics(path, spacing)
        output["branch_length_mm"].append(length)
        output["tortuosity"].append(tortuosity)
        output["curvature_rad_per_mm"].append(curvature)
    return output


def _finite(values) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    return values[np.isfinite(values)]


_G_SAMPLES: list = []
_G_SPACING = None


def _distributions_worker(i: int) -> Dict[str, List[float]]:
    return extract_vessel_distributions(_G_SAMPLES[i], _G_SPACING)


def pooled_vessel_distributions(samples, voxel_spacing_mm: Sequence[float], desc: str, num_workers=None) -> Dict[str, List[float]]:
    global _G_SAMPLES, _G_SPACING
    pooled = {key: [] for key in FEATURES}
    _G_SAMPLES, _G_SPACING = samples, voxel_spacing_mm
    # fork shares the samples with the workers instead of pickling them.
    with ProcessPoolExecutor(max_workers=num_workers or os.cpu_count(), mp_context=mp.get_context("fork")) as ex:
        for values in tqdm(ex.map(_distributions_worker, range(len(samples))), total=len(samples), desc=desc, unit="mask"):
            for key in FEATURES:
                pooled[key].extend(values[key])
    _G_SAMPLES = []
    return pooled


def run_anatomical_plausibility_analysis(
    real,
    candidates: Mapping[str, list],
    output_dir: str,
    voxel_spacing_mm: Sequence[float],
) -> List[Dict[str, float | str]]:
    """
    Compare pooled branch statistics of each candidate set (e.g. generated samples and a
    held-out real baseline) against the real reference set.
    """
    pooled_real = pooled_vessel_distributions(real, voxel_spacing_mm, desc="Vessel statistics (real reference)")
    rows = []
    for name, samples in candidates.items():
        pooled = pooled_vessel_distributions(samples, voxel_spacing_mm, desc=f"Vessel statistics ({name})")
        for feature in FEATURES:
            real_values = _finite(pooled_real[feature])
            candidate_values = _finite(pooled[feature])
            if not len(real_values) or not len(candidate_values):
                continue
            ks = stats.ks_2samp(real_values, candidate_values)
            rows.append({
                "candidate": name,
                "feature": feature,
                "real_n": len(real_values),
                "candidate_n": len(candidate_values),
                "real_mean": float(real_values.mean()),
                "candidate_mean": float(candidate_values.mean()),
                "real_median": float(np.median(real_values)),
                "candidate_median": float(np.median(candidate_values)),
                "wasserstein_distance": float(stats.wasserstein_distance(real_values, candidate_values)),
                "ks_statistic": float(ks.statistic),
                "ks_pvalue": float(ks.pvalue),
            })

    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "vessel_distribution_comparison.csv")
    with open(output_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["candidate", "feature"])
        writer.writeheader()
        writer.writerows(rows)
    return rows
