"""
Checks that the Voreen graphs were extracted from the masks the other methods use. Per task: the number of cases (every case
must have a graph file), the NIfTI header shape of every mask against the expected (X, Y, Z) volume size, and where the graph
points land in the voxel frame of load_seg_xyz: the fraction inside the volume and the fraction on a foreground voxel of the
mask (sparse coords cache, nearest voxel). The first cases of every task also have their sparse coords cache entry compared
with the NIfTI mask.
Writes <paths.analysis_dir()>/alignment.md (alignment_<task>.md for a single task):
    python -m representation_learning.graphs.check_alignment rep_learning.task=insted
(rep_learning.task=all checks the three tasks.)
"""
import os

import nibabel as nib
import numpy as np

from representation_learning.config import load_rep_config
from representation_learning.datasets.common import load_seg_xyz
from representation_learning.experiments.common import check_graph_files, load_mask_coords
from representation_learning.experiments.registry import TASK_NAMES, load_case_table
from representation_learning.graphs.voreen_graph import graph_vtp_path, read_vtp, world_to_voxel_xyz
from representation_learning.paths import analysis_dir

NUM_CACHE_SPOT_CHECKS = 2


def linear_indices(coords_xyz, volume_size_xyz):
    _, size_y, size_z = volume_size_xyz
    coords_xyz = np.asarray(coords_xyz, dtype=np.int64)
    return (coords_xyz[:, 0] * size_y + coords_xyz[:, 1]) * size_z + coords_xyz[:, 2]


def case_alignment(mask_path, vtp_path, mask_coords, volume_size_xyz):
    """(header (X,Y,Z) shape, fraction of points in the volume, fraction of points on a foreground voxel)."""
    header_shape_xyz = tuple(nib.load(mask_path).shape[::-1])
    points, _, _ = read_vtp(vtp_path)
    voxel = np.rint(world_to_voxel_xyz(points, mask_path)).astype(np.int64)
    inside = np.all((voxel >= 0) & (voxel < np.asarray(volume_size_xyz)), axis=1)
    on_foreground = np.zeros(len(points), dtype=bool)
    on_foreground[inside] = np.isin(
        linear_indices(voxel[inside], volume_size_xyz), linear_indices(mask_coords, volume_size_xyz)
    )
    return header_shape_xyz, float(inside.mean()), float(on_foreground.mean())


def task_report(cfg, task):
    cases = load_case_table(cfg, task)
    check_graph_files(cases)
    coords = load_mask_coords(cases)
    shape_mismatches, inside, on_foreground, names = [], [], [], cases.basenames
    for mask_path in cases.mask_paths:
        vtp_path = graph_vtp_path(cases.graph_dir, os.path.basename(mask_path))
        shape, frac_inside, frac_foreground = case_alignment(mask_path, vtp_path, coords[mask_path], cases.volume_size_xyz)
        if shape != tuple(cases.volume_size_xyz):
            shape_mismatches.append((os.path.basename(mask_path), shape))
        inside.append(frac_inside)
        on_foreground.append(frac_foreground)
    cache_mismatches = [
        os.path.basename(path)
        for path in cases.mask_paths[:NUM_CACHE_SPOT_CHECKS]
        if not np.array_equal(coords[path], np.argwhere(load_seg_xyz(path) > 0).astype(np.int32))
    ]
    inside, on_foreground = np.array(inside), np.array(on_foreground)
    worst = int(np.argmin(on_foreground))
    return {
        "task": task,
        "cases": len(cases.mask_paths),
        "expected_volume_xyz": tuple(cases.volume_size_xyz),
        "shape_mismatches": shape_mismatches,
        "cache_spot_check_mismatches": cache_mismatches,
        "inside_volume_min": float(inside.min()),
        "on_foreground_mean": float(on_foreground.mean()),
        "on_foreground_min": float(on_foreground.min()),
        "on_foreground_worst_case": names[worst],
        "cases_below_0.95": int((on_foreground < 0.95).sum()),
    }


def format_report(reports):
    lines = ["# Voreen graph <-> mask alignment", ""]
    lines.append(
        "Graph points are NIfTI world coordinates; they are mapped with the inverse of the mask's affine to the stored "
        "(Z, Y, X) indices and reversed to the (X, Y, Z) frame of load_seg_xyz. The foreground fraction is measured on "
        "the nearest voxel against the sparse coords cache of the mask."
    )
    lines.append("")
    lines.append(
        "| task | cases | volume (X,Y,Z) | header shape mismatches | cache spot-check mismatches "
        "| points in volume (min over cases) | points on foreground (mean / min over cases) | worst case | cases < 0.95 |"
    )
    lines.append("|" + "---|" * 9)
    for r in reports:
        lines.append(
            f"| {r['task']} | {r['cases']} | {r['expected_volume_xyz']} "
            f"| {len(r['shape_mismatches'])} | {len(r['cache_spot_check_mismatches'])} | {r['inside_volume_min']:.4f} "
            f"| {r['on_foreground_mean']:.4f} / {r['on_foreground_min']:.4f} | {r['on_foreground_worst_case']} "
            f"| {r['cases_below_0.95']} |"
        )
    for r in reports:
        if r["shape_mismatches"]:
            lines += ["", f"Shape mismatches of {r['task']}: {r['shape_mismatches']}"]
    return "\n".join(lines) + "\n"


def main():
    cfg = load_rep_config()
    requested = cfg.rep_learning.task
    tasks = TASK_NAMES if requested == "all" else (requested,)
    reports = [task_report(cfg, task) for task in tasks]
    text = format_report(reports)
    os.makedirs(analysis_dir(), exist_ok=True)
    path = os.path.join(analysis_dir(), "alignment.md" if requested == "all" else f"alignment_{requested}.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
