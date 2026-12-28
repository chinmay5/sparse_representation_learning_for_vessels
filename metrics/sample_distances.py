"""
Pairwise distances between samples, used by MMD / COV / 1-NNA.

Distances:
  - "dice":    1 - Dice(A, B) on the full-resolution foreground voxels
  - "iou":     1 - IoU(A, B)
  - "chamfer": symmetric Chamfer distance (mm) between skeleton point clouds,
               CD(A, B) = 0.5 * (mean_a min_b |a - b| + mean_b min_a |a - b|)

Voxel-overlap distances saturate at 1.0 whenever two thin structures do not overlap,
which makes nearest-neighbour metrics tie-heavy; the Chamfer distance stays
informative for non-overlapping samples.
"""

import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from typing import List, Optional, Sequence

import numpy as np
from scipy.spatial import cKDTree
from tqdm import tqdm

OVERLAP_METRICS = ("dice", "iou")
DISTANCE_METRICS = OVERLAP_METRICS + ("chamfer",)


def skeleton_point_cloud(
    rep,
    voxel_spacing_mm: Sequence[float],
    max_points: Optional[int],
    seed: int = 0,
) -> np.ndarray:
    """Skeleton voxel centres in mm, uniformly subsampled to at most `max_points` (deterministic)."""
    points = np.asarray(rep.skeleton_coords, dtype=np.float64) * np.asarray(voxel_spacing_mm, dtype=np.float64)
    if max_points is not None and len(points) > max_points:
        idx = np.random.default_rng(seed).choice(len(points), size=max_points, replace=False)
        points = points[np.sort(idx)]
    return points


def _overlap_distance(inter: int, na: int, nb: int, metric: str) -> float:
    if na == 0 and nb == 0:
        return 0.0
    if na == 0 or nb == 0:
        return 1.0
    if metric == "dice":
        return 1.0 - 2.0 * inter / (na + nb)
    return 1.0 - inter / (na + nb - inter)


def _chamfer(tree_a: cKDTree, points_a: np.ndarray, tree_b: cKDTree, points_b: np.ndarray) -> float:
    if len(points_a) == 0 and len(points_b) == 0:
        return 0.0
    if len(points_a) == 0 or len(points_b) == 0:
        return float("inf")
    a_to_b, _ = tree_b.query(points_a)
    b_to_a, _ = tree_a.query(points_b)
    return float(0.5 * (a_to_b.mean() + b_to_a.mean()))


# Worker state, inherited through fork so the large sample lists are never pickled.
_G_A: list = []
_G_B: list = []
_G_METRIC = None
_G_WITHIN = False
_G_TREES = {}


def _tree(points: np.ndarray, key) -> Optional[cKDTree]:
    if key not in _G_TREES:
        _G_TREES[key] = cKDTree(points) if len(points) else None
    return _G_TREES[key]


def _distance_row(i: int):
    a = _G_A[i]
    targets = _G_A if _G_WITHIN else _G_B
    js = range(i + 1, len(targets)) if _G_WITHIN else range(len(targets))
    row = np.empty(len(js), dtype=np.float64)
    if _G_METRIC in OVERLAP_METRICS:
        bitmap = np.zeros(int(np.prod(a.shape)), dtype=bool)
        bitmap[a.fg_idx] = True
        for k, j in enumerate(js):
            b = targets[j]
            inter = int(np.count_nonzero(bitmap[b.fg_idx]))
            row[k] = _overlap_distance(inter, a.fg_count, b.fg_count, _G_METRIC)
    else:
        tree_a = _tree(a, ("A", i))
        for k, j in enumerate(js):
            b = targets[j]
            tree_b = _tree(b, ("A" if _G_WITHIN else "B", j))
            row[k] = _chamfer(tree_a, a, tree_b, b)
    return i, np.asarray(list(js), dtype=np.int64), row


def pairwise_distance_matrix(
    A: List,
    B: Optional[List] = None,
    metric: str = "dice",
    num_workers: Optional[int] = None,
    desc: str = "Distances",
) -> np.ndarray:
    """
    D[i, j] = dist(A[i], B[j]); with B=None the symmetric within-set matrix of A (zero diagonal).

    A and B hold `BinaryVolumeRep`s for "dice"/"iou" and (P, 3) point arrays for "chamfer".
    Distances are float64 so that ties are exact rather than float32 rounding artefacts.
    """
    global _G_A, _G_B, _G_METRIC, _G_WITHIN, _G_TREES
    if metric not in DISTANCE_METRICS:
        raise ValueError(f"Unknown distance metric {metric!r}. Use one of {DISTANCE_METRICS}.")
    within = B is None
    _G_A, _G_B, _G_METRIC, _G_WITHIN, _G_TREES = A, ([] if within else B), metric, within, {}
    D = np.zeros((len(A), len(A) if within else len(B)), dtype=np.float64)

    workers = num_workers or os.cpu_count()
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as ex:
        for i, js, row in tqdm(ex.map(_distance_row, range(len(A)), chunksize=4), total=len(A), desc=desc, unit="row"):
            D[i, js] = row
            if within:
                D[js, i] = row
    _G_A, _G_B, _G_TREES = [], [], {}
    return D
