import numpy as np
import os
import random
import torch
import torch.nn.functional as F

def set_reproducible_seed(seed: int = 42):
    """Fix all random seeds for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    # PyTorch RNGs
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # CuDNN deterministic settings (may slow things down)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Enforce use of only deterministic algorithms (PyTorch ≥1.8)
    torch.use_deterministic_algorithms(True)

    # (Optional) For CUDA: ensure workspace-config for certain backends
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"


def match_sparse_coords(pred_coords: torch.Tensor, query_coords: torch.Tensor) -> torch.Tensor:
    """
    For each query coord, return the index of the predicted voxel at the same coord, or -1.

    Args:
        pred_coords: (N, 4) int coords (batch_idx, x, y, z) of the predicted voxels, assumed unique.
        query_coords: (M, 4) int coords (batch_idx, x, y, z) to look up.

    Returns:
        (M,) long tensor of indices into pred_coords, -1 where no predicted voxel matches.
    """
    pred_coords = pred_coords.to(torch.int64)
    query_coords = query_coords.to(device=pred_coords.device, dtype=torch.int64)
    num_pred = pred_coords.shape[0]

    # Give every coord a unique id, then build a lookup table
    # unique id -> predicted voxel index (-1 if none).
    unique_coords, inverse = torch.unique(
        torch.cat([pred_coords, query_coords], dim=0), dim=0, return_inverse=True
    )
    pred_map = torch.full((unique_coords.shape[0],), -1, dtype=torch.long, device=pred_coords.device)
    pred_map[inverse[:num_pred]] = torch.arange(num_pred, device=pred_coords.device)
    return pred_map[inverse[num_pred:]]


class SparseDiceLoss(torch.nn.Module):
    """
    Batch-level soft Dice loss between sparse occupancy logits and sparse GT voxels.

    Computed over the decoded region only:
        p = sigmoid(logits) over all predicted voxels,
        t = 1 for predicted voxels whose coord is a target, else 0,
        loss = 1 - (2 * sum(p * t) + eps) / (sum(p) + sum(t) + eps).
    Predictions on non-target voxels inflate sum(p), so false positives are penalised.

    Assumption: the decoder's output support contains every GT voxel inside the decoded
    region (holds for this architecture without input dilation). Targets with no matching
    predicted voxel are therefore outside the decoded chunk and are excluded from sum(t).
    """

    eps = 1e-6

    def forward(self, pred_coords: torch.Tensor, pred_logits: torch.Tensor,
                target_coords: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred_coords: (N, 4) int coords (batch_idx, x, y, z), e.g. reconst_x.coords.
            pred_logits: (N, 1) or (N,) occupancy logits, e.g. reconst_x.feats.
            target_coords: (M, 4) int coords (batch_idx, x, y, z) of GT-occupied voxels.

        Returns:
            Scalar loss tensor.
        """
        probs = torch.sigmoid(pred_logits.reshape(pred_coords.shape[0]))
        matched = match_sparse_coords(pred_coords, target_coords)
        target = torch.zeros_like(probs)
        target[matched[matched >= 0]] = 1.0
        # If sum(p) and sum(t) are both 0 this is eps / eps = 1, i.e. a zero loss still in the graph.
        dice = (2 * (probs * target).sum() + self.eps) / (probs.sum() + target.sum() + self.eps)
        return 1 - dice


class SparseSkeletonRecallLoss(torch.nn.Module):
    """
    Skeleton recall loss (Kirchhoff et al., 2024) on sparse occupancy logits.

    loss = 1 - sum_s p_s / N_s, where s runs over the GT skeleton voxels that match a
    predicted voxel (i.e. lie in the decoded region) and N_s is their count.

    Assumption: same as SparseDiceLoss. Skeleton voxels are a subset of the GT voxels, so
    skeleton voxels with no matching predicted voxel are outside the decoded chunk and are
    excluded. Skeleton coords are assumed unique.
    """

    def forward(self, pred_coords: torch.Tensor, pred_logits: torch.Tensor,
                skeleton_coords: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred_coords: (N, 4) int coords (batch_idx, x, y, z), e.g. reconst_x.coords.
            pred_logits: (N, 1) or (N,) occupancy logits, e.g. reconst_x.feats.
            skeleton_coords: (S, 4) int coords (batch_idx, x, y, z) of GT skeleton voxels.

        Returns:
            Scalar loss tensor.
        """
        logits = pred_logits.reshape(pred_coords.shape[0])
        matched = match_sparse_coords(pred_coords, skeleton_coords)
        matched = matched[matched >= 0]
        if matched.numel() == 0:
            # No skeleton voxel in the decoded region: zero loss that still supports backward.
            return logits.sum() * 0
        return 1 - torch.sigmoid(logits[matched]).mean()


class SparseBCELoss(torch.nn.Module):
    """
    Binary cross-entropy on sparse occupancy logits, averaged separately over target and
    non-target predicted voxels.

    Reproduces the old CE baseline (pre-Dice train_vae.py compute_loss_fast, dilation off),
    i.e. its matched + unmatched BCE with weight 1 each:
        recon_loss     = mean BCE(logit, 1) over predicted voxels whose coord is a target,
        unmatched_loss = mean BCE(logit, 0) over predicted voxels whose coord is not a target,
        loss = recon_loss + unmatched_loss.
    An empty group contributes a zero that still supports backward.

    Assumption: same as SparseDiceLoss. Predicted coords are unique, and targets with no
    matching predicted voxel are outside the decoded chunk, so they are ignored.
    """

    def forward(self, pred_coords: torch.Tensor, pred_logits: torch.Tensor,
                target_coords: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred_coords: (N, 4) int coords (batch_idx, x, y, z), e.g. reconst_x.coords.
            pred_logits: (N, 1) or (N,) occupancy logits, e.g. reconst_x.feats.
            target_coords: (M, 4) int coords (batch_idx, x, y, z) of GT-occupied voxels.

        Returns:
            Scalar loss tensor.
        """
        logits = pred_logits.reshape(pred_coords.shape[0])
        matched = match_sparse_coords(pred_coords, target_coords)
        is_target = torch.zeros_like(logits, dtype=torch.bool)
        is_target[matched[matched >= 0]] = True
        return self._mean_bce(logits[is_target], 1.0) + self._mean_bce(logits[~is_target], 0.0)

    @staticmethod
    def _mean_bce(logits: torch.Tensor, target_value: float) -> torch.Tensor:
        """Mean BCE-with-logits of `logits` against a constant target; zero (in the graph) if empty."""
        if logits.numel() == 0:
            # Sum over an empty selection: a zero loss that still supports backward.
            return logits.sum()
        return F.binary_cross_entropy_with_logits(logits, torch.full_like(logits, target_value))


def compute_loss(outputs: dict, batch: dict, kl_weight: float) -> tuple:
    """
    Sparse-AE training loss: Dice + BCE (SparseBCELoss, the old CE baseline's matched +
    unmatched terms) + skeleton recall on the decoded voxels, plus kl_weight * KL.

    Args:
        outputs: VAE forward dict with 'reconst_x' (SparseTensor) and 'posterior'
            (DiagonalGaussianDistribution).
        batch: sparse_collate_fn batch on the model device; needs the target_* and skeleton_* keys.
        kl_weight: weight of the KL term (callers pass cfg.training.vae_weight).

    Returns:
        (total_loss, loss_dict), loss_dict holding floats for 'loss', 'dice_loss', 'bce_loss',
        'skeleton_recall_loss' and 'kl_loss'.

    Raises:
        ValueError: if the decoder predicted no voxels.
    """
    reconst_x = outputs['reconst_x']
    if reconst_x.coords.shape[0] == 0:
        raise ValueError("No predicted voxels. Check model output.")
    target_coords = torch.cat([batch['target_batch_idx'][:, None], batch['target_sparse_index']], dim=1)
    skeleton_coords = torch.cat([batch['skeleton_batch_idx'][:, None], batch['skeleton_sparse_index']], dim=1)

    dice_loss = SparseDiceLoss()(reconst_x.coords, reconst_x.feats, target_coords)
    bce_loss = SparseBCELoss()(reconst_x.coords, reconst_x.feats, target_coords)
    skeleton_recall_loss = SparseSkeletonRecallLoss()(reconst_x.coords, reconst_x.feats, skeleton_coords)
    # Sparse latents have shape (N, C), so the KL is reduced over dims=(1,).
    kl_loss = outputs['posterior'].kl(dims=(1,)).mean()

    total_loss = dice_loss + bce_loss + skeleton_recall_loss + kl_weight * kl_loss

    loss_dict = {
        'loss': total_loss.item(),
        'dice_loss': dice_loss.item(),
        'bce_loss': bce_loss.item(),
        'skeleton_recall_loss': skeleton_recall_loss.item(),
        'kl_loss': kl_loss.item(),
    }
    return total_loss, loss_dict
