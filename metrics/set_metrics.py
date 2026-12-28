"""
Set-level generative metrics.

Distance-matrix metrics (Achlioptas et al. 2018; Yang et al. 2019):
  - MMD: mean distance from each reference sample to its nearest candidate
  - COV: fraction of reference samples that are the nearest neighbour of some candidate
  - 1-NNA: leave-one-out 1-NN two-sample test accuracy (0.5 is ideal)

Tie handling: a nearest-neighbour query with several equally close samples picks one of them
uniformly at random (COV), and a 1-NNA query whose same-set and cross-set nearest distances
are equal counts as half correct (the expected accuracy under random tie-breaking).

Feature metrics on classifier embeddings:
  - FID (Heusel et al. 2017), KID (Binkowski et al. 2018, unbiased, cubic polynomial kernel),
  - precision / recall / density / coverage (Naeem et al. 2020).
"""

from typing import Dict

import numpy as np
from scipy import linalg
from scipy.spatial.distance import cdist


# =========================
# Distance-matrix metrics
# =========================

def _argmin_random_ties(D: np.ndarray, axis: int, rng: np.random.Generator) -> np.ndarray:
    """argmin along `axis`, choosing uniformly among exactly tied minima."""
    D = np.moveaxis(D, axis, -1)
    is_min = D == D.min(axis=-1, keepdims=True)
    # A random score per entry; the argmax over tied minima is a uniform pick among them.
    scores = np.where(is_min, rng.random(D.shape), -1.0)
    return np.argmax(scores, axis=-1)


def tie_fraction(D: np.ndarray, axis: int) -> float:
    """Fraction of nearest-neighbour queries along `axis` whose minimum is not unique."""
    D = np.moveaxis(D, axis, -1)
    return float(np.mean(np.sum(D == D.min(axis=-1, keepdims=True), axis=-1) > 1))


def compute_mmd_cov(D_rg: np.ndarray, rng: np.random.Generator) -> Dict[str, float]:
    """
    MMD and COV from a reference-vs-candidate distance matrix D_rg of shape (N_ref, N_cand).

      mmd_r2g: mean over reference samples of the nearest candidate distance (standard MMD)
      mmd_g2r: mean over candidates of the nearest reference distance
      cov_r2g: unique nearest references of the candidates / N_ref (standard COV)
      cov_g2r: unique nearest candidates of the references / N_cand
    """
    n_ref, n_cand = D_rg.shape
    return {
        "mmd_r2g": float(np.mean(D_rg.min(axis=1))),
        "mmd_g2r": float(np.mean(D_rg.min(axis=0))),
        "cov_r2g": float(len(np.unique(_argmin_random_ties(D_rg, 0, rng))) / n_ref),
        "cov_g2r": float(len(np.unique(_argmin_random_ties(D_rg, 1, rng))) / n_cand),
    }


def _nn_correct(d_same: np.ndarray, d_cross: np.ndarray) -> np.ndarray:
    return np.where(d_same < d_cross, 1.0, np.where(d_same == d_cross, 0.5, 0.0))


def compute_1nna(D_rr: np.ndarray, D_gg: np.ndarray, D_rg: np.ndarray) -> Dict[str, float]:
    """
    1-NNA: label every sample by its nearest neighbour among all other samples.
    0.5 means the sets are indistinguishable; 1.0 means perfectly separable.
    """
    n_ref, n_cand = D_rr.shape[0], D_gg.shape[0]
    if n_ref < 2 or n_cand < 2:
        raise ValueError(f"1-NNA requires at least 2 samples per set. Got {n_ref} reference, {n_cand} candidate.")
    d_rr = D_rr + np.diag(np.full(n_ref, np.inf))
    d_gg = D_gg + np.diag(np.full(n_cand, np.inf))
    correct_ref = _nn_correct(d_rr.min(axis=1), D_rg.min(axis=1))
    correct_cand = _nn_correct(d_gg.min(axis=1), D_rg.min(axis=0))
    acc_ref, acc_cand = float(correct_ref.mean()), float(correct_cand.mean())
    return {
        "1nna_overall": float((correct_ref.sum() + correct_cand.sum()) / (n_ref + n_cand)),
        "1nna_balanced": 0.5 * (acc_ref + acc_cand),
        "1nna_real": acc_ref,
        "1nna_gen": acc_cand,
        "1nna_tie_fraction": float(np.mean(np.concatenate([
            d_rr.min(axis=1) == D_rg.min(axis=1),
            d_gg.min(axis=1) == D_rg.min(axis=0),
        ]))),
    }


# =========================
# Feature metrics
# =========================

def frechet_distance(feat_ref: np.ndarray, feat_cand: np.ndarray, eps: float = 1e-6) -> float:
    mu1, mu2 = feat_ref.mean(axis=0), feat_cand.mean(axis=0)
    sigma1 = np.cov(feat_ref, rowvar=False)
    sigma2 = np.cov(feat_cand, rowvar=False)
    covmean, _ = linalg.sqrtm(sigma1 @ sigma2, disp=False)
    if not np.isfinite(covmean).all():
        # Same regularisation as pytorch-fid for near-singular covariance products.
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset) @ (sigma2 + offset))
    covmean = covmean.real
    diff = mu1 - mu2
    return float(diff @ diff + np.trace(sigma1) + np.trace(sigma2) - 2.0 * np.trace(covmean))


def kernel_inception_distance(feat_ref: np.ndarray, feat_cand: np.ndarray) -> float:
    """Unbiased MMD^2 with the polynomial kernel k(x, y) = (x.y / d + 1)^3."""
    d = feat_ref.shape[1]
    m, n = len(feat_ref), len(feat_cand)
    k_rr = (feat_ref @ feat_ref.T / d + 1.0) ** 3
    k_cc = (feat_cand @ feat_cand.T / d + 1.0) ** 3
    k_rc = (feat_ref @ feat_cand.T / d + 1.0) ** 3
    return float(
        (k_rr.sum() - np.trace(k_rr)) / (m * (m - 1))
        + (k_cc.sum() - np.trace(k_cc)) / (n * (n - 1))
        - 2.0 * k_rc.mean()
    )


def _kth_neighbour_radii(features: np.ndarray, k: int) -> np.ndarray:
    """Distance to the k-th nearest neighbour, excluding the sample itself."""
    distances = cdist(features, features)
    return np.partition(distances, k, axis=1)[:, k]


def compute_prdc(feat_ref: np.ndarray, feat_cand: np.ndarray, k: int = 5) -> Dict[str, float]:
    """Precision, recall, density and coverage with k-NN balls (Naeem et al. 2020)."""
    ref_radii = _kth_neighbour_radii(feat_ref, k)
    cand_radii = _kth_neighbour_radii(feat_cand, k)
    d_rc = cdist(feat_ref, feat_cand)
    inside_ref_balls = d_rc < ref_radii[:, None]
    return {
        "precision": float(inside_ref_balls.any(axis=0).mean()),
        "recall": float((d_rc < cand_radii[None, :]).any(axis=1).mean()),
        "density": float(inside_ref_balls.sum(axis=0).mean() / k),
        "coverage": float((d_rc.min(axis=1) < ref_radii).mean()),
    }
