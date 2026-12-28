"""
Folder-level reconstruction evaluation.

Pairs every `<case>_pred.nii.gz` in a prediction folder with `<case>.nii.gz` in a
ground-truth folder and reports Dice, clDice, Betti-0/1 errors and HD95.
Per-case values are written to `metrics_per_case.csv` and the summary to
`metrics_summary.json` inside the prediction folder.
"""

import csv
import glob
import json
import multiprocessing as mp
import os
from typing import Dict, List, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
from tqdm import tqdm

from metrics.segmentation import compute_case_metrics

METRIC_KEYS = ("dice", "cl_dice", "betti0_err", "betti1_err", "hd95")


def _compute_single_case(args) -> Dict[str, float]:
    pred_path, gt_path, spacing, include_hd95 = args
    gt_nii = nib.load(gt_path)
    gt = np.asanyarray(gt_nii.dataobj) > 0
    pred = np.asanyarray(nib.load(pred_path).dataobj) > 0
    if spacing is None:
        # Predictions are saved with an identity affine, so the GT header is the source of truth.
        spacing = tuple(float(z) for z in gt_nii.header.get_zooms()[:3])
    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch for {os.path.basename(pred_path)}: pred {pred.shape}, gt {gt.shape}")
    metrics = compute_case_metrics(pred, gt, spacing=spacing, include_hd95=include_hd95)
    return {"filename": os.path.basename(pred_path), **metrics}


def _collect_pairs(
    prediction_dir: str,
    gt_dir: str,
    expected_files: Optional[Sequence[str]],
    strict_missing_gt: bool,
) -> Tuple[List[Tuple[str, str]], List[str]]:
    """Return (pred_path, gt_path) pairs and the GT names that were missing."""
    if expected_files is not None:
        # Evaluate exactly the expected cases, so stray predictions in the folder never enter the average.
        names = [os.path.basename(f) for f in expected_files]
        pred_paths = [os.path.join(prediction_dir, n.replace(".nii.gz", "_pred.nii.gz")) for n in names]
        missing_pred = [p for p in pred_paths if not os.path.exists(p)]
        if missing_pred:
            raise FileNotFoundError(f"Missing {len(missing_pred)} prediction files, e.g. {missing_pred[:5]}")
    else:
        pred_paths = sorted(glob.glob(os.path.join(prediction_dir, "*_pred.nii.gz")))
        if not pred_paths:
            raise ValueError(f"No prediction files found in: {prediction_dir}")

    pairs, missing_gt = [], []
    for pred_path in pred_paths:
        gt_name = os.path.basename(pred_path).replace("_pred.nii.gz", ".nii.gz")
        gt_path = os.path.join(gt_dir, gt_name)
        if os.path.exists(gt_path):
            pairs.append((pred_path, gt_path))
        else:
            missing_gt.append(gt_name)
    if missing_gt and strict_missing_gt:
        raise ValueError("Missing GT files for predictions: " + ", ".join(sorted(missing_gt)))
    if not pairs:
        raise ValueError("No prediction/GT pairs available for metric computation.")
    return pairs, missing_gt


def summarize_case_metrics(per_case: List[Dict[str, float]]) -> Dict[str, float]:
    """Mean and sample std per metric. HD95 averages finite cases and counts the infinite ones."""
    summary: Dict[str, float] = {"num_cases": len(per_case)}
    for key in METRIC_KEYS:
        if key not in per_case[0]:
            continue
        values = np.asarray([case[key] for case in per_case], dtype=np.float64)
        finite = values[np.isfinite(values)]
        summary[key] = float(finite.mean()) if finite.size else float("inf")
        summary[f"{key}_std"] = float(finite.std(ddof=1)) if finite.size > 1 else 0.0
        if key == "hd95":
            summary["hd95_inf_cases"] = int(values.size - finite.size)
    return summary


def _write_artifacts(prediction_dir: str, per_case: List[Dict[str, float]], summary: Dict[str, float]) -> None:
    with open(os.path.join(prediction_dir, "metrics_per_case.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_case[0].keys()))
        writer.writeheader()
        writer.writerows(per_case)
    with open(os.path.join(prediction_dir, "metrics_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


def format_case_metrics(metrics: Dict[str, float]) -> str:
    text = (
        f"Dice: {metrics['dice']:.4f} | clDice: {metrics['cl_dice']:.4f} | "
        f"Betti0 err: {metrics['betti0_err']:.2f} | Betti1 err: {metrics['betti1_err']:.2f}"
    )
    if "hd95" in metrics:
        text += f" | HD95: {metrics['hd95']:.3f} mm"
    return text


def evaluate_prediction_folder(
    prediction_dir: str,
    gt_dir: str,
    expected_files: Optional[Sequence[str]] = None,
    include_hd95: bool = True,
    spacing: Optional[Sequence[float]] = None,
    num_workers: Optional[int] = None,
    strict_missing_gt: bool = True,
    save_artifacts: bool = True,
) -> Dict[str, float]:
    """
    Evaluate all predictions in `prediction_dir` against `gt_dir`.

    Args:
      expected_files: if given, evaluate exactly these cases (GT filenames or paths)
        and fail if any prediction is missing. Otherwise every `*_pred.nii.gz` is used.
      include_hd95: also compute HD95 in mm.
      spacing: voxel spacing (array-axis order) for HD95; None reads it from each GT header.
      strict_missing_gt: raise if a prediction has no GT; otherwise skip and count it.
    """
    pairs, missing_gt = _collect_pairs(prediction_dir, gt_dir, expected_files, strict_missing_gt)
    spacing = None if spacing is None else tuple(spacing)
    worker_args = [(pred_path, gt_path, spacing, include_hd95) for pred_path, gt_path in pairs]
    if num_workers is None:
        num_workers = max(1, min(8, (os.cpu_count() or 1) - 1))

    per_case = []
    if num_workers <= 1:
        results = map(_compute_single_case, worker_args)
        for case in tqdm(results, total=len(worker_args), desc="Reconstruction metrics"):
            print(f"{case['filename']} => {format_case_metrics(case)}")
            per_case.append(case)
    else:
        with mp.get_context("spawn").Pool(processes=num_workers) as pool:
            results = pool.imap_unordered(_compute_single_case, worker_args)
            for case in tqdm(results, total=len(worker_args), desc="Reconstruction metrics"):
                print(f"{case['filename']} => {format_case_metrics(case)}")
                per_case.append(case)
    per_case.sort(key=lambda case: case["filename"])

    summary = summarize_case_metrics(per_case)
    summary["num_missing_gt"] = len(missing_gt)
    print(f"Mean over {summary['num_cases']} cases | {format_case_metrics(summary)}")
    if "hd95_inf_cases" in summary:
        print(f"HD95 infinite (one mask empty) cases: {summary['hd95_inf_cases']}")

    if save_artifacts:
        _write_artifacts(prediction_dir, per_case, summary)
    return summary


if __name__ == '__main__':
    from dense_conv_baseline.dataset import DenseVoxelDataset
    from environment_setup import load_config

    cfg = load_config()
    # Directory to evaluate. This can be the output of the validation or the inference.
    target_dir = os.path.join(cfg.dense_vae_training.output_dir, "inference_results")
    test_files = DenseVoxelDataset(cfg=cfg, split="test", augment=False).files
    output = evaluate_prediction_folder(
        prediction_dir=target_dir,
        gt_dir=cfg.data.processed_dir_isotropic_cropped,
        expected_files=test_files,
    )
    for k, v in output.items():
        print(f"{k}: {v:.5f}")
