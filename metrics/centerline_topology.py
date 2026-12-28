"""
Centerline topology / shape statistics of generated vs real vessel volumes, VesselTok included.

VesselTok samples are 256^3 occupancy volumes on their own grid, so they cannot enter metrics/compute_generative_metrics.py
(which needs aligned grids); the statistics here do not depend on the grid alignment.

Per sample (all on skeletons): Betti-0, Betti-1 (and Betti-2 as a sanity check, ~0 on skeletons).
Per branch (pooled over the samples of a set): tortuosity.

Sets
  our_train / our_test   real splits of our dataset (sparse cache, 0.5 mm isotropic grid)
  ours_gen               our generated samples ("two_stage" of GEN_DIRS in metrics/compute_generative_metrics.py)
  dense_gen              dense baseline samples ("dense" of GEN_DIRS in metrics/compute_generative_metrics.py)
  vt_gen                 VesselTok unconditional samples (256^3 occupancy)
  vt_train / vt_test     VesselTok GT occupancy at 256^3, split by VesselTok's combined-dataset pickles
The VesselTok folders are set in metrics/centerline_topology.yaml.

Comparisons (candidate vs reference)
  ours_vs_ourGT        ours_gen   vs our_train
  dense_vs_ourGT       dense_gen  vs our_train
  vesseltok_vs_ourGT   vt_gen     vs our_train
  vesseltok_vs_vtGT    vt_gen     vs vt_train
  ourGT_test_vs_train  our_test   vs our_train
  vtGT_test_vs_train   vt_test    vs vt_train

Wasserstein distance (W): plain for tortuosity; for the Betti numbers also divided by the standard deviation of the
reference set (W/std), the value reported in the paper.

All sets go through the same code path: threshold, no post-processing, skimage `skeletonize` via
metrics.volumes.attach_skeletons, `betti_numbers` on the skeleton, branches and tortuosity from
metrics.anatomical_plausibility.

Run from the repo root with the project environment (no GPU needed):
    python -m metrics.centerline_topology
Optional dotlist overrides: centerline_topology.max_per_set=3 centerline_topology.output_dir=<dir>   (smoke test)
"""

import csv
import glob
import multiprocessing as mp
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List

import nibabel as nib
import numpy as np
from omegaconf import OmegaConf
from scipy import stats
from tqdm import tqdm

from environment_setup import PROJECT_ROOT_DIR, load_file_config
from metrics.anatomical_plausibility import _extract_branches, _path_metrics
from metrics.compute_generative_metrics import GEN_DIRS, SKELETON_CACHE_NAME
from metrics.segmentation import betti_numbers
from metrics.volumes import BinaryVolumeRep, attach_skeletons, load_generated_dataset, load_real_split


# =========================
# User-editable constants
# =========================

VT_RESOLUTION = 256

OUR_TRAIN_SPLIT = "train"
OUR_TEST_SPLIT = "test"
THRESHOLD = 0.5

# Branch smoothing in anatomical_plausibility is defined in mm. The same spacing is used for every set
# (also VesselTok's), so that all sets are smoothed by the same number of voxels.
VOXEL_SPACING_MM = (0.5, 0.5, 0.5)

CONFIG_PATH = os.path.join(PROJECT_ROOT_DIR, "metrics", "centerline_topology.yaml")
NUM_WORKERS = None  # None -> os.cpu_count()

# name -> (candidate set, reference set)
COMPARISONS = {
    "ours_vs_ourGT": ("ours_gen", "our_train"),
    "dense_vs_ourGT": ("dense_gen", "our_train"),
    "vesseltok_vs_ourGT": ("vt_gen", "our_train"),
    "vesseltok_vs_vtGT": ("vt_gen", "vt_train"),
    "ourGT_test_vs_train": ("our_test", "our_train"),
    "vtGT_test_vs_train": ("vt_test", "vt_train"),
}
FEATURES = ("betti0", "betti1", "tortuosity")
BETTI_FEATURES = ("betti0", "betti1")  # also reported as W / std of the reference set


# =========================
# Loading
# =========================

def load_vesseltok_volume(path: str) -> BinaryVolumeRep:
    """Load a VesselTok 256^3 occupancy NIfTI as is (no transpose; orientation does not matter here)."""
    volume = np.asanyarray(nib.load(path).dataobj)
    expected = (VT_RESOLUTION,) * 3
    if volume.shape != expected:
        raise ValueError(f"Expected {expected}, got {volume.shape} for {path}")
    fg_idx = np.flatnonzero((volume > THRESHOLD).ravel(order="C")).astype(np.int64)
    return BinaryVolumeRep(shape=expected, fg_idx=fg_idx, fg_count=int(fg_idx.size), name=os.path.basename(path))


def load_vesseltok_volumes(paths: List[str], desc: str) -> List[BinaryVolumeRep]:
    return [load_vesseltok_volume(p) for p in tqdm(paths, desc=desc, unit="file")]


def vesseltok_generated_paths(gen_dir, max_samples) -> List[str]:
    paths = sorted(p for p in glob.glob(os.path.join(gen_dir, "*")) if p.endswith(".nii.gz"))
    if not paths:
        raise FileNotFoundError(f"No .nii.gz files in {gen_dir}")
    return paths[:max_samples] if max_samples is not None else paths


def vesseltok_gt_paths(split_dir, gt_dir, split: str, max_samples) -> List[str]:
    """GT occupancy files of one VesselTok split ('<centerline>.vtp' in the split pickle -> '<centerline>.nii.gz')."""
    with open(os.path.join(split_dir, f"{split}_combined_files.pkl"), "rb") as f:
        centerline_paths = pickle.load(f)
    paths = []
    for centerline_path in sorted(centerline_paths):
        stem = os.path.basename(centerline_path)[: -len(".vtp")]
        path = os.path.join(gt_dir, f"{stem}.nii.gz")
        if not os.path.exists(path):
            raise FileNotFoundError(f"VesselTok {split} case without GT occupancy: {path}")
        paths.append(path)
    return paths[:max_samples] if max_samples is not None else paths


# =========================
# Per-sample statistics on skeletons
# =========================

_G_REPS: List[BinaryVolumeRep] = []


def _sample_stats_worker(i: int) -> Dict:
    coords = np.asarray(_G_REPS[i].skeleton_coords, dtype=np.int64)
    if len(coords) == 0:
        return {"betti": (0, 0, 0), "tortuosity": np.zeros(0)}
    lo = coords.min(0)
    skeleton = np.zeros(tuple(coords.max(0) - lo + 1), dtype=bool)
    skeleton[tuple((coords - lo).T)] = True
    spacing = np.asarray(VOXEL_SPACING_MM, dtype=float)
    tortuosity = [_path_metrics(path, spacing)[1] for path in _extract_branches(skeleton)]
    return {"betti": betti_numbers(skeleton), "tortuosity": np.asarray(tortuosity, dtype=float)}


def compute_set_stats(reps: List[BinaryVolumeRep]) -> Dict:
    """Per-sample Betti numbers and pooled finite per-branch tortuosity of skeletonised reps."""
    global _G_REPS
    _G_REPS = reps
    per_sample = []
    # fork shares the reps with the workers instead of pickling them.
    with ProcessPoolExecutor(max_workers=NUM_WORKERS or os.cpu_count(), mp_context=mp.get_context("fork")) as ex:
        for result in tqdm(ex.map(_sample_stats_worker, range(len(reps))), total=len(reps), desc="Betti / branches", unit="mask"):
            per_sample.append(result)
    _G_REPS = []

    betti = np.asarray([r["betti"] for r in per_sample], dtype=np.int64)
    tortuosity = np.concatenate([r["tortuosity"] for r in per_sample])
    return {
        "names": [rep.name for rep in reps],
        "skeleton_voxels": np.asarray([len(rep.skeleton_coords) for rep in reps]),
        "num_branches": np.asarray([len(r["tortuosity"]) for r in per_sample]),
        "betti0": betti[:, 0],
        "betti1": betti[:, 1],
        "betti2": betti[:, 2],
        "tortuosity": tortuosity[np.isfinite(tortuosity)],
    }


# =========================
# Comparison and output
# =========================

def comparison_rows(name: str, candidate: str, reference: str, set_stats: Dict[str, Dict]) -> List[Dict]:
    rows = []
    for feature in FEATURES:
        ref_values = np.asarray(set_stats[reference][feature], dtype=float)
        cand_values = np.asarray(set_stats[candidate][feature], dtype=float)
        ks = stats.ks_2samp(ref_values, cand_values)
        wasserstein = float(stats.wasserstein_distance(ref_values, cand_values))
        ref_std = float(ref_values.std())
        rows.append({
            "comparison": name,
            "candidate": candidate,
            "reference": reference,
            "feature": feature,
            "n_ref": len(ref_values),
            "n_cand": len(cand_values),
            "ref_mean": float(ref_values.mean()),
            "cand_mean": float(cand_values.mean()),
            "ref_std": ref_std,
            "cand_std": float(cand_values.std()),
            "ref_median": float(np.median(ref_values)),
            "cand_median": float(np.median(cand_values)),
            "wasserstein_distance": wasserstein,
            # Reported for the Betti numbers only; tortuosity is reported as the plain distance.
            "wasserstein_over_ref_std": wasserstein / ref_std if feature in BETTI_FEATURES and ref_std > 0 else None,
            "ks_statistic": float(ks.statistic),
            "ks_pvalue": float(ks.pvalue),
        })
    return rows


def write_csv(path: str, rows: List[Dict]) -> None:
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_set_outputs(output_dir: str, set_stats: Dict[str, Dict]) -> None:
    sample_rows = []
    for set_name, s in set_stats.items():
        for i, name in enumerate(s["names"]):
            sample_rows.append({
                "set": set_name, "name": name,
                "betti0": int(s["betti0"][i]), "betti1": int(s["betti1"][i]), "betti2": int(s["betti2"][i]),
                "skeleton_voxels": int(s["skeleton_voxels"][i]), "num_branches": int(s["num_branches"][i]),
            })
        np.savez(os.path.join(output_dir, f"tortuosity_{set_name}.npz"), tortuosity=s["tortuosity"])
    write_csv(os.path.join(output_dir, "per_sample_betti.csv"), sample_rows)


def print_summary(set_stats: Dict[str, Dict], rows: List[Dict]) -> None:
    print("\n=== Sets ===")
    for set_name, s in set_stats.items():
        print(
            f"{set_name:10s} n={len(s['names']):5d}  empty skeletons={int(np.sum(s['skeleton_voxels'] == 0)):3d}  "
            f"branches={len(s['tortuosity']):8d}  max betti2={int(s['betti2'].max())}"
        )
    print("\n=== Comparisons (mean | median; ref vs cand) ===")
    header = f"{'comparison':22s}{'feature':12s}{'n_ref':>8s}{'n_cand':>8s}{'ref_mean':>10s}{'cand_mean':>10s}{'ref_med':>9s}{'cand_med':>9s}{'W':>9s}{'W/std':>9s}{'KS':>8s}{'KS_p':>10s}"
    print(header)
    for r in rows:
        normalized = r["wasserstein_over_ref_std"]
        normalized = "-" if normalized is None else f"{normalized:.3f}"
        print(
            f"{r['comparison']:22s}{r['feature']:12s}{r['n_ref']:8d}{r['n_cand']:8d}"
            f"{r['ref_mean']:10.3f}{r['cand_mean']:10.3f}{r['ref_median']:9.3f}{r['cand_median']:9.3f}"
            f"{r['wasserstein_distance']:9.3f}{normalized:>9s}{r['ks_statistic']:8.3f}{r['ks_pvalue']:10.2e}"
        )


# =========================
# Main
# =========================

def main():
    cfg = OmegaConf.merge(OmegaConf.load(CONFIG_PATH), load_file_config(), OmegaConf.from_cli(sys.argv[1:]))
    settings = cfg.centerline_topology
    vesseltok = settings.vesseltok
    output_dir = os.path.join(PROJECT_ROOT_DIR, settings.output_dir)
    max_per_set = settings.max_per_set
    os.makedirs(output_dir, exist_ok=True)

    # The real-split skeletons are those of the generative metrics (shared cache), the others are cached in output_dir.
    real_cache = os.path.join(cfg.data.processed_dir_isotropic_cropped_cache, SKELETON_CACHE_NAME)

    sets = {
        "our_train": (load_real_split(cfg, OUR_TRAIN_SPLIT, max_samples=max_per_set), real_cache),
        "our_test": (load_real_split(cfg, OUR_TEST_SPLIT, max_samples=max_per_set), real_cache),
        "ours_gen": (load_generated_dataset(GEN_DIRS["two_stage"], max_samples=max_per_set, threshold=THRESHOLD), None),
        "dense_gen": (load_generated_dataset(GEN_DIRS["dense"], max_samples=max_per_set, threshold=THRESHOLD), None),
        "vt_gen": (load_vesseltok_volumes(vesseltok_generated_paths(vesseltok.generated_dir, max_per_set), "Loading VesselTok samples"), None),
        "vt_train": (load_vesseltok_volumes(vesseltok_gt_paths(vesseltok.split_dir, vesseltok.gt_dir, "train", max_per_set), "Loading VesselTok GT train"), None),
        "vt_test": (load_vesseltok_volumes(vesseltok_gt_paths(vesseltok.split_dir, vesseltok.gt_dir, "test", max_per_set), "Loading VesselTok GT test"), None),
    }

    set_stats = {}
    for set_name, (reps, cache_path) in sets.items():
        if cache_path is None:
            cache_path = os.path.join(output_dir, f"skeleton_cache_{set_name}.pkl")
        print(f"\n--- {set_name}: {len(reps)} volumes, shape {reps[0].shape} ---")
        attach_skeletons(reps, cache_path=cache_path, num_workers=NUM_WORKERS, desc=f"Skeletonizing {set_name}")
        set_stats[set_name] = compute_set_stats(reps)

    rows = []
    for name, (candidate, reference) in COMPARISONS.items():
        rows += comparison_rows(name, candidate, reference, set_stats)

    save_set_outputs(output_dir, set_stats)
    write_csv(os.path.join(output_dir, "centerline_comparison.csv"), rows)
    print_summary(set_stats, rows)
    print(f"\nWrote outputs to: {output_dir}")


if __name__ == "__main__":
    main()
