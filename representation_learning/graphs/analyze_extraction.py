"""
Betti numbers of the Voreen vessel graph against its segmentation mask, per case.
    mask   beta0 = 26-connected foreground components, beta1 via the Euler characteristic (metrics/segmentation.py
           betti_numbers, the function of the reconstruction metrics), on the mask cropped to its foreground box
           (+1 voxel margin as crop_to_shared_foreground)
    graph  beta0 = connected components, beta1 = E - V + beta0 (cycle rank), V = all graph points, E = segments;
           computed on the raw multigraph (self-loops and duplicate segments counted) and on the simplified graph
Missing mask components: the 26-connected components of the mask (same cropped mask, connectivity as beta0) that no
graph point lands on. A graph point is mapped to the voxel frame as in check_alignment.py (inverse affine, axis
reversal, np.rint) and counts for the component only if that voxel itself is foreground; points off the foreground
(or outside the mask's foreground box) are ignored, there is no nearest-foreground snapping.
Writes per_case_<task>.csv and, from every per-case CSV present, summary.md (mean |delta|, fraction of exact
matches and mean signed delta = graph - mask, and the missing-component volume, per task) under
<paths.analysis_dir()>/analyze_extraction/:
    python -m representation_learning.graphs.analyze_extraction rep_learning.task=insted
Cases are processed by rep_learning.analysis.num_workers processes.
"""
import csv
import multiprocessing
import os

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from skimage.measure import label
from tqdm import tqdm

from metrics.segmentation import betti_numbers
from representation_learning.config import load_rep_config
from representation_learning.experiments.common import check_graph_files, load_mask_coords
from representation_learning.experiments.registry import TASK_NAMES, load_case_table
from representation_learning.graphs.voreen_graph import graph_vtp_path, read_vtp, world_to_voxel_xyz
from representation_learning.paths import analysis_dir

CSV_FIELDS = (
    "task", "case", "mask_voxels", "graph_nodes", "graph_segments", "self_loops", "duplicate_segments",
    "mask_b0", "mask_b1",
    "graph_b0_raw", "graph_b1_raw", "graph_b0_simplified", "graph_b1_simplified",
    "num_missing_components", "missing_voxel_fraction", "largest_missing_component_voxels", "num_mask_voxels",
)
FLOAT_FIELDS = ("missing_voxel_fraction",)
GRAPH_VARIANTS = ("raw", "simplified")
MARKDOWN_COLUMNS = (
    "cases", "mask b0", "mask b1", "graph b0", "graph b1", "mean |Δb0|", "mean |Δb1|", "b0 exact", "b1 exact",
    "mean Δb0", "mean Δb1",
)


def crop_to_foreground_box(coords_xyz):
    """(boolean mask of the foreground voxels coords_xyz on their box plus a 1-voxel margin, box origin in (X, Y, Z))."""
    lower = coords_xyz.min(axis=0) - 1
    shape = coords_xyz.max(axis=0) - lower + 2
    mask = np.zeros(shape, dtype=bool)
    shifted = coords_xyz - lower
    mask[shifted[:, 0], shifted[:, 1], shifted[:, 2]] = True
    return mask, lower


def mask_betti_numbers(mask):
    """(beta0, beta1) of the cropped boolean mask."""
    b0, b1, _ = betti_numbers(mask)
    return b0, b1


def missing_component_stats(mask, box_origin, points_voxel):
    """
    (number of mask components without a graph point, their voxels, voxels of the largest one) for the cropped mask
    `mask` with box origin `box_origin` and the continuous voxel coordinates `points_voxel` of the graph points.
    """
    components, num_components = label(mask, connectivity=3, return_num=True)
    voxel = np.rint(points_voxel).astype(np.int64) - box_origin
    inside = np.all((voxel >= 0) & (voxel < np.asarray(mask.shape)), axis=1)
    voxel = voxel[inside]
    hit_labels = np.unique(components[voxel[:, 0], voxel[:, 1], voxel[:, 2]])
    component_voxels = np.bincount(components.ravel(), minlength=num_components + 1)
    is_missing = np.ones(num_components + 1, dtype=bool)
    is_missing[0] = False  # background
    is_missing[hit_labels] = False
    missing_voxels = component_voxels[is_missing]
    largest = int(missing_voxels.max()) if len(missing_voxels) else 0
    return int(is_missing.sum()), int(missing_voxels.sum()), largest


def graph_betti_numbers(num_nodes, segments):
    """(beta0, beta1 = E - V + beta0) of the graph with `num_nodes` nodes and the (E,2) segments (multigraph as given)."""
    ones = np.ones(len(segments), dtype=np.int8)
    adjacency = coo_matrix((ones, (segments[:, 0], segments[:, 1])), shape=(num_nodes, num_nodes))
    b0, _ = connected_components(adjacency, directed=False)
    return int(b0), int(len(segments) - num_nodes + b0)


def simplify_segments(segments):
    """Segments without self-loops and with each undirected node pair once."""
    no_loops = segments[segments[:, 0] != segments[:, 1]]
    return np.unique(np.sort(no_loops, axis=1), axis=0)


def analyze_case(job):
    """CSV row of one case; job = (task, mask path, graph vtp path, mask foreground coords)."""
    task, mask_path, vtp_path, coords_xyz = job
    points, segments, _ = read_vtp(vtp_path)
    num_nodes = len(points)
    b0_raw, b1_raw = graph_betti_numbers(num_nodes, segments)
    simplified = simplify_segments(segments)
    b0_simplified, b1_simplified = graph_betti_numbers(num_nodes, simplified)
    mask, box_origin = crop_to_foreground_box(coords_xyz)
    mask_b0, mask_b1 = mask_betti_numbers(mask)
    num_missing, missing_voxels, largest_missing = missing_component_stats(
        mask, box_origin, world_to_voxel_xyz(points, mask_path)
    )
    num_self_loops = int((segments[:, 0] == segments[:, 1]).sum())
    return {
        "task": task,
        "case": os.path.basename(mask_path),
        "mask_voxels": len(coords_xyz),
        "graph_nodes": num_nodes,
        "graph_segments": len(segments),
        "self_loops": num_self_loops,
        "duplicate_segments": len(segments) - num_self_loops - len(simplified),
        "mask_b0": mask_b0,
        "mask_b1": mask_b1,
        "graph_b0_raw": b0_raw,
        "graph_b1_raw": b1_raw,
        "graph_b0_simplified": b0_simplified,
        "graph_b1_simplified": b1_simplified,
        "num_missing_components": num_missing,
        "missing_voxel_fraction": missing_voxels / len(coords_xyz),
        "largest_missing_component_voxels": largest_missing,
        "num_mask_voxels": len(coords_xyz),
    }


def analyze_task(cfg, task):
    cases = load_case_table(cfg, task)
    check_graph_files(cases)
    coords = load_mask_coords(cases)
    jobs = [
        (task, path, graph_vtp_path(cases.graph_dir, os.path.basename(path)), coords[path]) for path in cases.mask_paths
    ]
    max_cases = cfg.rep_learning.analysis.debug_max_cases
    if max_cases is not None:
        jobs = jobs[: int(max_cases)]
    with multiprocessing.get_context("fork").Pool(int(cfg.rep_learning.analysis.num_workers)) as pool:
        return list(tqdm(pool.imap(analyze_case, jobs), total=len(jobs), desc=f"Betti {task}"))


def write_per_case_csv(rows, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def read_per_case_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return [
            {
                key: value if key in ("task", "case") else float(value) if key in FLOAT_FIELDS else int(value)
                for key, value in row.items()
            }
            for row in csv.DictReader(f)
        ]


def summarize_variant(rows, variant):
    """Markdown table cells of one task and graph variant (delta = graph - mask)."""
    mask_b0 = np.array([row["mask_b0"] for row in rows])
    mask_b1 = np.array([row["mask_b1"] for row in rows])
    graph_b0 = np.array([row[f"graph_b0_{variant}"] for row in rows])
    graph_b1 = np.array([row[f"graph_b1_{variant}"] for row in rows])
    delta_b0, delta_b1 = graph_b0 - mask_b0, graph_b1 - mask_b1
    return [
        str(len(rows)),
        f"{mask_b0.mean():.2f}",
        f"{mask_b1.mean():.2f}",
        f"{graph_b0.mean():.2f}",
        f"{graph_b1.mean():.2f}",
        f"{np.abs(delta_b0).mean():.2f}",
        f"{np.abs(delta_b1).mean():.2f}",
        f"{(delta_b0 == 0).mean():.3f}",
        f"{(delta_b1 == 0).mean():.3f}",
        f"{delta_b0.mean():+.2f}",
        f"{delta_b1.mean():+.2f}",
    ]


def format_summary(rows_by_task):
    lines = [
        "# Voreen graph extraction vs segmentation: Betti numbers",
        "",
        "Mask: beta0 = 26-connected foreground components, beta1 from the Euler characteristic "
        "(metrics/segmentation.py betti_numbers). Graph: beta0 = connected components, beta1 = E - V + beta0. "
        "Delta = graph - mask. 'raw' counts the multigraph as extracted (self-loops and duplicate segments included), "
        "'simplified' removes self-loops and duplicate segments. Exact = fraction of cases with delta 0.",
        "",
        "| task | graph | " + " | ".join(MARKDOWN_COLUMNS) + " |",
        "|" + "---|" * (len(MARKDOWN_COLUMNS) + 2),
    ]
    for task, rows in rows_by_task.items():
        for variant in GRAPH_VARIANTS:
            lines.append(f"| {task} | {variant} | " + " | ".join(summarize_variant(rows, variant)) + " |")
    lines += ["", "| task | cases | mean nodes | mean segments | self-loops (total) | duplicate segments (total) |", "|---|---|---|---|---|---|"]
    for task, rows in rows_by_task.items():
        lines.append(
            f"| {task} | {len(rows)} | {np.mean([r['graph_nodes'] for r in rows]):.0f} "
            f"| {np.mean([r['graph_segments'] for r in rows]):.0f} | {sum(r['self_loops'] for r in rows)} "
            f"| {sum(r['duplicate_segments'] for r in rows)} |"
        )
    lines += [
        "",
        "Missing components: 26-connected mask components that no graph point lands on (a point counts only if its "
        "rounded voxel is foreground). Fraction = missing component voxels / all foreground voxels.",
        "",
        "| task | cases | mean missing fraction | max missing fraction | median largest missing component (voxels) "
        "| max largest missing component (voxels) |",
        "|---|---|---|---|---|---|",
    ]
    for task, rows in rows_by_task.items():
        fraction = np.array([row["missing_voxel_fraction"] for row in rows])
        largest = np.array([row["largest_missing_component_voxels"] for row in rows])
        lines.append(
            f"| {task} | {len(rows)} | {fraction.mean():.4f} | {fraction.max():.4f} | {np.median(largest):.0f} "
            f"| {largest.max()} |"
        )
    return "\n".join(lines) + "\n"


def extraction_analysis_dir():
    return os.path.join(analysis_dir(), "analyze_extraction")


def write_summary():
    """summary.md from the per-case CSVs that exist."""
    rows_by_task = {}
    for task in TASK_NAMES:
        path = os.path.join(extraction_analysis_dir(), f"per_case_{task}.csv")
        if os.path.exists(path):
            rows_by_task[task] = read_per_case_csv(path)
    text = format_summary(rows_by_task)
    os.makedirs(extraction_analysis_dir(), exist_ok=True)
    with open(os.path.join(extraction_analysis_dir(), "summary.md"), "w", encoding="utf-8") as f:
        f.write(text)
    return text


def main():
    cfg = load_rep_config()
    task = cfg.rep_learning.task
    rows = analyze_task(cfg, task)
    write_per_case_csv(rows, os.path.join(extraction_analysis_dir(), f"per_case_{task}.csv"))
    print(write_summary())


if __name__ == "__main__":
    main()
