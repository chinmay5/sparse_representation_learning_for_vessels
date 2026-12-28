"""
Evaluate generative quality of 3D binary segmentation volumes.

Candidate sets are compared with a real reference set (REAL_SPLIT):
  - one generated set per entry of GEN_DIRS (name -> folder of samples)
  - "real_heldout": real samples of HELDOUT_SPLIT, the real-vs-real baseline, i.e. the
                    score a generator that perfectly matches the data distribution would get

Metrics:
  - MMD / COV / 1-NNA on two sample distances:
      dice     1 - Dice on full-resolution voxels
      chamfer  symmetric Chamfer distance (mm) between skeleton point clouds
  - FID / KID / precision / recall / density / coverage on embeddings of the
    anatomy classifier (metrics/anatomy_classifier.py, train it first)
  - Optional vessel/airway branch statistics (metrics/anatomical_plausibility.py)

Size-matched protocol: all these metrics depend on the set sizes, so in each of NUM_DRAWS
draws, n samples are drawn from the reference set and from every candidate set, with
n = min(candidate sizes). Values are reported as mean +- std over the draws. Reference
subsets and the real-real distance matrix are shared between all candidates (every
generated set and the held-out baseline), so the comparison is paired.

Important constants to edit are at the top of the file.
"""

import json
import os
from typing import Dict, List

import numpy as np

from environment_setup import PROJECT_ROOT_DIR, load_config
from metrics.sample_distances import OVERLAP_METRICS, pairwise_distance_matrix, skeleton_point_cloud
from metrics.set_metrics import (
    compute_1nna,
    compute_mmd_cov,
    compute_prdc,
    frechet_distance,
    kernel_inception_distance,
    tie_fraction,
)
from metrics.volumes import (
    attach_skeletons,
    load_generated_dataset,
    load_real_split,
    print_foreground_stats,
    validate_aligned_grids,
)


# =========================
# User-editable constants
# =========================

# Generated sets to evaluate: name -> folder of ZYX-saved *.nii.gz masks.
GEN_DIRS = {
    "two_stage": os.path.join(PROJECT_ROOT_DIR, "outputs", "generative_model", "skel_recall", "samples"),
    "dense": os.path.join(
        PROJECT_ROOT_DIR, "outputs", "dense_vae_training_more_compressed_skel_recall_lambda_1", "dense_latent_flow_matching", "inference_samples"
    ),
}
OUTPUT_DIR = os.path.join(PROJECT_ROOT_DIR, "outputs", "generative_metrics", "skel_recall_vs_dense")
REAL_SPLIT = "train"
HELDOUT_SPLIT = "test"

# Sample distances for MMD / COV / 1-NNA: "dice" or "iou" (voxel overlap) and/or "chamfer".
DISTANCE_METRICS = ("dice", "chamfer")
# Skeleton points per sample for the Chamfer distance (uniform subsample, fixed seed).
SKELETON_POINTS = 4096

# Size-matched draws.
NUM_DRAWS = 10
SEED = 0

# Feature metrics on the anatomy classifier embeddings.
COMPUTE_FEATURE_METRICS = True
PRDC_K = 5

# Binarization threshold. For uint8 masks saved as 0/1, 0.5 is correct.
THRESHOLD = 0.5

# Optional deterministic caps for debugging only. Keep None for final metrics.
MAX_REAL = None
MAX_GEN = None

# Multiprocessing: number of worker processes (None -> os.cpu_count()).
NUM_WORKERS = None

# Simple vessel statistics extracted from skeleton branches.
COMPUTE_ANATOMICAL_METRICS = True
VOXEL_SPACING_MM = (0.5, 0.5, 0.5)

# Real-split skeletons are cached here and reused across runs.
SKELETON_CACHE_NAME = "metrics_skeleton_cache_v1.pkl"

# Direction in which each metric improves, used only for printing.
LOWER_IS_BETTER = ("mmd_r2g", "mmd_g2r", "fid", "kid")
CLOSER_TO_HALF_IS_BETTER = ("1nna_overall", "1nna_balanced", "1nna_real", "1nna_gen")


# =========================
# Size-matched evaluation
# =========================

def _aggregate(per_draw: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    return {
        key: {
            "mean": float(np.mean([d[key] for d in per_draw])),
            "std": float(np.std([d[key] for d in per_draw], ddof=1)) if len(per_draw) > 1 else 0.0,
        }
        for key in per_draw[0]
    }


def make_draws(n_ref: int, candidate_sizes: Dict[str, int], rng: np.random.Generator):
    n = min(min(candidate_sizes.values()), n_ref)
    draws = []
    for _ in range(NUM_DRAWS):
        draw = {"reference": np.sort(rng.choice(n_ref, n, replace=False))}
        for name, size in candidate_sizes.items():
            draw[name] = np.sort(rng.choice(size, n, replace=False))
        draws.append(draw)
    return n, draws


def distance_metrics_over_draws(D_rr, D_cc, D_rc, draws, candidate: str, metric: str, rng) -> Dict:
    per_draw = []
    for draw in draws:
        r, c = draw["reference"], draw[candidate]
        sub_rc = D_rc[np.ix_(r, c)]
        values = {
            **compute_mmd_cov(sub_rc, rng),
            **compute_1nna(D_rr[np.ix_(r, r)], D_cc[np.ix_(c, c)], sub_rc),
            "nn_tie_fraction_r2g": tie_fraction(sub_rc, axis=1),
            "nn_tie_fraction_g2r": tie_fraction(sub_rc, axis=0),
        }
        if metric in OVERLAP_METRICS:
            values["zero_overlap_fraction"] = float(np.mean(sub_rc >= 1.0))
        per_draw.append(values)
    return _aggregate(per_draw)


def feature_metrics_over_draws(F_ref, F_cand, draws, candidate: str) -> Dict:
    per_draw = []
    for draw in draws:
        f_ref, f_cand = F_ref[draw["reference"]], F_cand[draw[candidate]]
        per_draw.append({
            "fid": frechet_distance(f_ref, f_cand),
            "kid": kernel_inception_distance(f_ref, f_cand),
            **compute_prdc(f_ref, f_cand, k=PRDC_K),
        })
    return _aggregate(per_draw)


def _sample_set(reps, metric: str):
    if metric == "chamfer":
        return [skeleton_point_cloud(rep, VOXEL_SPACING_MM, SKELETON_POINTS, seed=SEED) for rep in reps]
    return reps


def print_results_table(results: Dict[str, Dict], candidates: List[str]) -> None:
    for group, metrics in results.items():
        print(f"\n--- {group} ---")
        print(f"{'metric':24s}" + "".join(f"{name:>26s}" for name in candidates))
        for key in metrics[candidates[0]]:
            hint = " (lower better)" if key in LOWER_IS_BETTER else " (0.5 best)" if key in CLOSER_TO_HALF_IS_BETTER else ""
            cells = "".join(
                f"{metrics[name][key]['mean']:>16.4f} ± {metrics[name][key]['std']:<7.4f}" for name in candidates
            )
            print(f"{key:24s}{cells}{hint}")


# =========================
# Main
# =========================

def main():
    cfg = load_config()
    rng = np.random.default_rng(SEED)

    real = load_real_split(cfg, REAL_SPLIT, max_samples=MAX_REAL)
    heldout = load_real_split(cfg, HELDOUT_SPLIT, max_samples=MAX_REAL)
    generated = {
        name: load_generated_dataset(folder, max_samples=MAX_GEN, threshold=THRESHOLD)
        for name, folder in GEN_DIRS.items()
    }
    candidates = {**generated, "real_heldout": heldout}
    ref_shape = validate_aligned_grids([("real", real), *candidates.items()])

    print("=== Loaded datasets ===")
    print(f"Reference: {len(real)} real samples from the {REAL_SPLIT} split")
    for name, reps in generated.items():
        print(f"Generated '{name}': {len(reps)} samples from {GEN_DIRS[name]}")
    print(f"Baseline : {len(heldout)} real samples from the {HELDOUT_SPLIT} split")
    print(f"Shape: {ref_shape}")
    print_foreground_stats("Real", real)
    for name, reps in generated.items():
        print_foreground_stats(f"Generated '{name}'", reps)
    print_foreground_stats("Held-out", heldout)

    n_match, draws = make_draws(len(real), {name: len(reps) for name, reps in candidates.items()}, rng)
    print(f"\nSize-matched protocol: {NUM_DRAWS} draws of n={n_match} samples per set\n")

    skeleton_cache = os.path.join(cfg.data.processed_dir_isotropic_cropped_cache, SKELETON_CACHE_NAME)
    if "chamfer" in DISTANCE_METRICS or COMPUTE_ANATOMICAL_METRICS:
        attach_skeletons(real + heldout, cache_path=skeleton_cache, num_workers=NUM_WORKERS, desc="Skeletonizing real")
        for name, reps in generated.items():
            attach_skeletons(reps, num_workers=NUM_WORKERS, desc=f"Skeletonizing generated '{name}'")

    results: Dict[str, Dict] = {}
    # All fork-based multiprocessing runs before CUDA is initialised for the classifier.
    for metric in DISTANCE_METRICS:
        print(f"Computing {metric} distances ...")
        ref_set = _sample_set(real, metric)
        D_rr = pairwise_distance_matrix(ref_set, metric=metric, num_workers=NUM_WORKERS, desc=f"{metric}: real-real")
        results[f"distance: {metric}"] = {}
        for name, reps in candidates.items():
            cand_set = _sample_set(reps, metric)
            D_cc = pairwise_distance_matrix(cand_set, metric=metric, num_workers=NUM_WORKERS, desc=f"{metric}: {name}-{name}")
            D_rc = pairwise_distance_matrix(ref_set, cand_set, metric=metric, num_workers=NUM_WORKERS, desc=f"{metric}: real-{name}")
            results[f"distance: {metric}"][name] = distance_metrics_over_draws(D_rr, D_cc, D_rc, draws, name, metric, rng)

    anatomy_rows = None
    if COMPUTE_ANATOMICAL_METRICS:
        from metrics.anatomical_plausibility import run_anatomical_plausibility_analysis

        print("\n=== Anatomical plausibility analysis ===")
        anatomy_rows = run_anatomical_plausibility_analysis(
            real, candidates, output_dir=OUTPUT_DIR, voxel_spacing_mm=VOXEL_SPACING_MM,
        )

    if COMPUTE_FEATURE_METRICS:
        from metrics.anatomy_classifier import CLASSIFIER_CKPT, extract_features, load_classifier

        if not os.path.exists(CLASSIFIER_CKPT):
            raise FileNotFoundError(f"No anatomy classifier at {CLASSIFIER_CKPT}. Train it with `python -m metrics.anatomy_classifier`.")
        model = load_classifier(CLASSIFIER_CKPT)
        F_ref = extract_features(model, real)
        results["classifier features"] = {
            name: feature_metrics_over_draws(F_ref, extract_features(model, reps), draws, name)
            for name, reps in candidates.items()
        }

    print("\n=== Metrics (mean ± std over size-matched draws) ===")
    print_results_table(results, list(candidates))
    print("\nInterpretation: compare each generated set with 'real_heldout'; the latter is what a perfect generator would score.")
    print("- Lower MMD / FID / KID is better; higher COV / precision / recall / density / coverage is better.")
    print("- 1-NNA closer to 0.5 is better; tie fractions show how often nearest neighbours were not unique.")

    if anatomy_rows is not None:
        print("\nBranch statistics vs real reference (lower Wasserstein/KS is better):")
        for row in anatomy_rows:
            print(
                f"- [{row['candidate']}] {row['feature']}: real={row['real_mean']:.4g}, "
                f"candidate={row['candidate_mean']:.4g}, W={row['wasserstein_distance']:.4g}, KS={row['ks_statistic']:.4g}"
            )

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    summary = {
        "config": {
            "gen_dirs": GEN_DIRS, "real_split": REAL_SPLIT, "heldout_split": HELDOUT_SPLIT,
            "n_real": len(real), "n_generated": {name: len(reps) for name, reps in generated.items()},
            "n_heldout": len(heldout),
            "n_per_draw": n_match, "num_draws": NUM_DRAWS, "seed": SEED,
            "distance_metrics": list(DISTANCE_METRICS), "skeleton_points": SKELETON_POINTS, "prdc_k": PRDC_K,
        },
        "results": results,
        "anatomical": anatomy_rows,
    }
    with open(os.path.join(OUTPUT_DIR, "generative_metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nWrote metrics to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
