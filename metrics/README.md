# Metrics

Two kinds of evaluation live here:

- **Generative metrics** (`compute_generative_metrics.py`): set-level
  comparison of unconditional samples with real data. There is no ground truth
  per sample.
- **Reconstruction / segmentation metrics** (`compute_recons_metric.py`,
  `segmentation.py`): per-case comparison of a prediction with its ground-truth
  mask.

Run everything from the repository root with the project environment. The
dataset paths come from `environment_setup.load_config()`. It merges
the files listed in `configs/local/config.yaml`, or in `configs/cluster/config.yaml` when
`SLURM_JOB_USER` is set. Any `key=value` arguments on the command line override
the config, e.g. `data.processed_dir_isotropic_cropped_cache=/path`.

| Module | Role |
| --- | --- |
| `compute_generative_metrics.py` | Generative evaluation entry point; edit the constants at the top |
| `volumes.py` | Loads real splits from the sparse cache and generated NIfTIs; skeletonization and skeleton cache |
| `sample_distances.py` | Pairwise sample distances: `dice`, `iou`, `chamfer` |
| `set_metrics.py` | MMD / COV / 1-NNA, FID / KID, precision / recall / density / coverage |
| `anatomical_plausibility.py` | Branch statistics (length, tortuosity, curvature, radius) |
| `anatomy_classifier.py` | 3D CNN whose embeddings are used for FID / KID / PRDC; trains with `python -m metrics.anatomy_classifier` |
| `segmentation.py` | Per-case Dice, clDice, Betti-0/1 errors, HD95 |
| `compute_recons_metric.py` | Folder-level evaluation of `<case>_pred.nii.gz` against ground truth |

## Generative metrics

### What is compared

- **Reference**: the real `REAL_SPLIT` (default `train`), loaded from the sparse
  dataset cache.
- **Candidates**:
  - one set per entry of `GEN_DIRS` (name -> folder of generated samples);
  - `real_heldout`, the real `HELDOUT_SPLIT` (default `test`). This is the
    real-vs-real baseline, the score of a generator that matches the data
    distribution perfectly.

Each candidate is scored against the same reference. Read a generated set's
numbers relative to `real_heldout`, not in absolute terms.

### Size-matched draws

MMD, COV, 1-NNA, FID, KID and PRDC all depend on the set sizes. In each of
`NUM_DRAWS` draws (default 10, seed `SEED`), `n` samples are drawn without
replacement from the reference and from every candidate. `n` is the minimum of
all set sizes, including the reference. Every metric is computed per draw and
reported as mean ± std over the draws.

Within a draw, all candidates share the reference subset. The distance matrices
are computed once on the full sets, and the real-real matrix is shared by all
candidates, so the comparison between candidates is paired. If `n` equals every
set size, all draws are identical and the std is 0, except for COV when random
tie-breaking applies.

### Distance-based metrics (MMD / COV / 1-NNA)

These are computed for each distance in `DISTANCE_METRICS`:

- `dice`: `1 - Dice` on the full-resolution foreground voxels (`iou` is also
  available as `1 - IoU`).
- `chamfer`: symmetric Chamfer distance in mm between skeleton point clouds,
  `0.5 * (mean_a min_b |a-b| + mean_b min_a |a-b|)`. Skeleton voxels are scaled by
  `VOXEL_SPACING_MM`, and each skeleton is uniformly subsampled to
  `SKELETON_POINTS` (4096) points with a fixed seed.

Notation: "r" is the reference and "g" is the candidate.

| Metric | Definition | Better |
| --- | --- | --- |
| `mmd_r2g` | Mean distance from each reference sample to its nearest candidate (standard MMD) | lower |
| `mmd_g2r` | Mean distance from each candidate to its nearest reference sample | lower |
| `cov_r2g` | Fraction of reference samples that are the nearest reference of some candidate (standard COV) | higher |
| `cov_g2r` | Fraction of candidates that are the nearest candidate of some reference sample | higher |
| `1nna_overall` | Leave-one-out 1-NN two-sample test accuracy over both sets | closer to 0.5 |
| `1nna_balanced` | Mean of `1nna_real` and `1nna_gen` | closer to 0.5 |
| `1nna_real` / `1nna_gen` | 1-NN accuracy on the reference / candidate samples only | closer to 0.5 |
| `1nna_tie_fraction` | Fraction of 1-NNA queries whose same-set and cross-set nearest distances are equal | diagnostic |
| `nn_tie_fraction_r2g` / `_g2r` | Fraction of nearest-neighbour queries whose minimum is not unique | diagnostic |
| `zero_overlap_fraction` | Fraction of reference-candidate pairs with no voxel overlap (distance 1.0); `dice`/`iou` only | diagnostic |

Ties are handled explicitly. COV breaks exact ties uniformly at random. A tied
1-NNA query counts as half correct. Voxel-overlap distances saturate at 1.0 for
thin structures that do not overlap. A high `zero_overlap_fraction` or high tie
fractions therefore mean that the `dice` results carry little information. In
that case, rely on `chamfer`.

### Classifier feature metrics (FID / KID / PRDC)

These are enabled with `COMPUTE_FEATURE_METRICS`. The features are the
128-dimensional penultimate embeddings of the anatomy classifier, a small 3D
CNN that predicts airway / cerebral vessel / pulmonary artery / pulmonary
artery+vein from the mask. Its input is the mask average-pooled by 4.

| Metric | Definition | Better |
| --- | --- | --- |
| `fid` | Fréchet distance between Gaussian fits of the reference and candidate embeddings | lower |
| `kid` | Unbiased MMD² with the cubic polynomial kernel `(x.y/d + 1)^3`; it can be slightly negative | lower |
| `precision` | Fraction of candidates inside some reference k-NN ball | higher |
| `recall` | Fraction of reference samples inside some candidate k-NN ball | higher |
| `density` | Mean number of reference k-NN balls containing a candidate, divided by k | higher (~1 for matching distributions) |
| `coverage` | Fraction of reference samples whose k-NN ball contains a candidate | higher |

The PRDC metrics use `k = PRDC_K` (5) and follow Naeem et al. 2020. If a draw has
fewer samples than the 128 embedding dimensions, the covariances are singular;
`sqrtm` may print a `LinAlgWarning` and FID is less reliable. The regularised
square root (eps on the diagonal) is used only if the result is not finite.

### Branch statistics (anatomical plausibility)

These are enabled with `COMPUTE_ANATOMICAL_METRICS`. Each skeleton is split
into branches between endpoints and junctions. Centrelines are resampled to
0.5 mm and Gaussian-smoothed (sigma 1.5 mm) before measuring. The following
values are pooled over all samples of a set:

- `branch_length_mm`: arc length of each branch;
- `tortuosity`: arc length divided by chord length;
- `curvature_rad_per_mm`: total turning angle divided by length;
- `radius_mm`: Euclidean distance transform of the mask at each skeleton voxel.

Each candidate's pooled distribution is compared with the pooled reference
distribution using the 1-D Wasserstein distance and the two-sample KS statistic
(lower is better for both). This analysis uses the full sets, not the
size-matched draws.

### Prerequisites

1. **Anatomy classifier** (for the feature metrics). Train it once:

   ```bash
   python -m metrics.anatomy_classifier
   ```

   This trains on `train`, selects the checkpoint by validation balanced accuracy,
   and writes `outputs/anatomy_classifier/best.pt` and `training_report.json`
   (val/test accuracy and confusion). The labels come from the filename prefix
   (`atm`, `aiib`, `aeropath`, `costa`, `hipas`, `parse`, `pulmonary_av`). Without
   the checkpoint, the evaluation stops with a `FileNotFoundError`. A CUDA GPU is
   required.
2. **Sparse dataset cache** for the real splits
   (`cfg.data.processed_dir_isotropic_cropped_cache`), as used for training.
3. **Skeleton cache** (built automatically). Real-split skeletons are cached in
   `<cfg.data.processed_dir_isotropic_cropped_cache>/metrics_skeleton_cache_v1.pkl`.
   They are keyed by filename and reused only when the foreground voxel count
   still matches. New entries are merged into the file. Generated sets are
   skeletonized on every run and are never cached.

### Generated sample format

Each folder in `GEN_DIRS` must contain `*.nii.gz` binary masks; other files are
ignored. The masks must be saved in the dataset's native NIfTI order (ZYX),
i.e. the model's XYZ volume after `.transpose(2, 1, 0)`. This is what
`generative_model/utils.save_volume` and the dense baseline write. They are
binarised with `> THRESHOLD` (0.5) and transposed back to XYZ on load. All
generated and real volumes must have the same array shape, otherwise loading
fails.

### Run

Edit the constants at the top of `metrics/compute_generative_metrics.py`:

- `GEN_DIRS`: name -> sample folder, one entry per generated set;
- `OUTPUT_DIR`: where results are written;
- `REAL_SPLIT` / `HELDOUT_SPLIT`, `DISTANCE_METRICS`, `NUM_DRAWS`, `SEED`,
  `COMPUTE_FEATURE_METRICS`, `COMPUTE_ANATOMICAL_METRICS`, `VOXEL_SPACING_MM`;
- `MAX_REAL` / `MAX_GEN`: deterministic caps for debugging only. Keep them `None`
  for final numbers.
- `NUM_WORKERS`: worker processes (`None` uses all CPUs).

```bash
python -m metrics.compute_generative_metrics
```

The script prints foreground statistics per set, a table with one column per
candidate (mean ± std over draws), and the branch statistics. It writes two
files to `OUTPUT_DIR`:

- `generative_metrics.json`: `config` (sample folders, set sizes, `n_per_draw`,
  draw settings), `results` (`distance: <metric>` and `classifier features`, each
  candidate -> metric -> `{mean, std}`), and `anatomical` (the branch-statistic
  rows);
- `vessel_distribution_comparison.csv`: one row per candidate and branch feature.
  It holds real/candidate counts, means and medians, the Wasserstein distance,
  the KS statistic and the KS p-value.

The distance matrices grow quadratically with the set sizes, and skeletonizing
full-resolution masks is slow. A full run takes a long time. Check a new setup
first with small `MAX_REAL` / `MAX_GEN` and `NUM_DRAWS`.

## Reconstruction / segmentation metrics

`segmentation.compute_case_metrics(pred, gt, spacing, include_hd95=True)`
compares one predicted binary mask with its ground truth. Both masks must share
the same shape and axis order, and `spacing` is in mm in that axis order. Both
masks are first cropped to the bounding box of their union, which does not
change any metric.

| Metric | Definition | Better |
| --- | --- | --- |
| `dice` | `2|P∩G| / (|P|+|G|)` | higher |
| `cl_dice` | clDice (Shit et al. 2021): harmonic mean of skeleton precision `|S(P)∩G|/|S(P)|` and skeleton sensitivity `|S(G)∩P|/|S(G)|` | higher |
| `betti0_err` | `|b0(P) - b0(G)|`, the difference in connected components (26-connected foreground) | lower |
| `betti1_err` | `|b1(P) - b1(G)|`, the difference in loops/handles, from the Euler characteristic | lower |
| `hd95` | 95th percentile of the pooled symmetric surface distances in mm (medpy definition) | lower |

Edge cases: if both masks are empty, the score is perfect (Dice/clDice 1, HD95
0). If exactly one mask is empty, the score is the worst possible (Dice/clDice
0, HD95 `inf`).

The inference scripts (`inference_vae_ours.py`,
`hierarchical/inference_hierarchical_vae_ours.py`) call `compute_case_metrics`
directly. They aggregate the results with
`compute_recons_metric.summarize_case_metrics`.

### Folder-level evaluation

`compute_recons_metric.evaluate_prediction_folder(prediction_dir, gt_dir, ...)`
pairs every `<case>_pred.nii.gz` in `prediction_dir` with `<case>.nii.gz` in
`gt_dir`. The prediction and GT arrays are compared exactly as stored, so they
must have the same shape and axis order. The function then computes the
metrics above in parallel (spawn pool, at most 8 workers by default).

- `expected_files`: if given, evaluate exactly these cases and fail on a missing
  prediction. Otherwise every `*_pred.nii.gz` file is used.
- `spacing`: HD95 spacing. `None` reads it from each GT header, because the
  predictions are saved with an identity affine.
- `include_hd95`, `strict_missing_gt` (raise on a prediction without GT),
  `save_artifacts`.

The summary contains the mean and sample std per metric. HD95 averages only the
finite cases and reports how many were infinite in `hd95_inf_cases`. The
function writes `metrics_per_case.csv` and `metrics_summary.json` into
`prediction_dir`.

Running the module directly evaluates the dense VAE inference output
(`<cfg.dense_vae_training.output_dir>/inference_results`). It compares this
output with `cfg.data.processed_dir_isotropic_cropped` on the `test` split:

```bash
python -m metrics.compute_recons_metric
```

To evaluate another folder, call `evaluate_prediction_folder` with that folder
(as `inference_total_seg_recons.py` does) or edit `target_dir` in the
`__main__` block.
