import os

# export SPARSE_ATTN_BACKEND=xformers
os.environ['SPARSE_ATTN_BACKEND'] = 'xformers'
from pathlib import Path
from typing import Tuple

import numpy as np
import nibabel as nib
import torch
from omegaconf import OmegaConf

from direct3d_s2.utils import instantiate_from_config
from metrics.compute_recons_metric import format_case_metrics, summarize_case_metrics
from metrics.segmentation import compute_case_metrics
from environment_setup import PROJECT_ROOT_DIR, load_config
from voxel_dataset import NiftiSegOccupancyDatasetSparse
import trimesh
from skimage import measure



VOXEL_GRID_SIZE = (640, 640, 832)


class SimpleVAELoader:
    """
    Simple loader for your trained VAE checkpoints. 
    Use this instead of Direct3DS2Pipeline since you only need the VAE.
    """
    
    @staticmethod
    def load_vae_from_checkpoint(checkpoint_path, device='cuda'):
        """
        Load VAE from your training checkpoint.
        
        Args:
            checkpoint_path: Path to your . ckpt file (e.g., 'outputs/checkpoints/latest.ckpt')
            device: 'cuda' or 'cpu'
        
        Returns:
            vae:  Loaded VAE model
            checkpoint_info: Dict with epoch, step, etc.
        """
        print(f"Loading VAE from {checkpoint_path}...")
        
        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        # Get config
        if 'config' in checkpoint:
            config = OmegaConf.create(checkpoint['config'])
        else:
            raise ValueError("Config not found in checkpoint and no config_path provided")
        
        # Instantiate VAE from config
        if config.model.type == "sparse_vae_384":
            vae = instantiate_from_config(config.model.sparse_vae_384)
        elif config.model.type == "sparse_vae_no_transformer_384":
            vae = instantiate_from_config(config.model.sparse_vae_no_transformer_384)
        else:
            raise ValueError(f"Unknown VAE type: {config.model.type}")
        
        # Load weights
        vae.load_state_dict(checkpoint['vae'])
        vae.to(device)
        vae.eval()
        
        print(f"✓ Loaded VAE (epoch {checkpoint.get('epoch', '?')}, step {checkpoint.get('global_step', '?')})")
        print(vae)
        checkpoint_info = {
            'epoch': checkpoint.get('epoch'),
            'global_step': checkpoint.get('global_step'),
            'config': config,
        }
        
        return vae, checkpoint_info


class SparseVAEWrapper: 
    """
    Modified wrapper that works with your checkpoints.
    """
    
    def __init__(self, checkpoint_path, device='cuda'):
        """
        Initialize VAE from your training checkpoint.
        
        Args:
            checkpoint_path: Path to your .ckpt file
            config_path: Path to config.yaml (optional)
            device: 'cuda' or 'cpu'
        """
        # Load VAE
        self.vae, checkpoint_info = SimpleVAELoader.load_vae_from_checkpoint(
            checkpoint_path, device
        )
        # Undo the chunk size parameter
        # NOTE: This is an important step else, the model only performs inference on a 
        # small chunk of the input and produces empty outputs for the rest.
        self.vae.decoder.chunk_size = 1
        self.vae.eval()
        # Extract resolution from config
        self.device = device
        self.vae_dtype = next(self.vae.parameters()).dtype
        
    
    def encode(self, sparse_sdf, sparse_coords, sample_posterior=False):
        """Encode sparse SDF to latent representation."""
        # Convert to tensors if needed
        if isinstance(sparse_sdf, np.ndarray):
            sparse_sdf = torch.from_numpy(sparse_sdf)
        if isinstance(sparse_coords, np.ndarray):
            sparse_coords = torch.from_numpy(sparse_coords).long()
        
        sparse_sdf = sparse_sdf.to(dtype=self.vae_dtype, device=self.device)
        sparse_coords = sparse_coords.to(device=self.device).long()
        
        if sparse_sdf.ndim == 1:
            sparse_sdf = sparse_sdf.unsqueeze(-1)
        
        # Create batch
        batch_idx = torch.zeros(len(sparse_sdf), dtype=torch.long, device=self.device)
        
        batch = {
            'sparse_occupancy':  sparse_sdf,
            'sparse_index': sparse_coords,
            'batch_idx': batch_idx
        }
        
        # Encode
        with torch.no_grad():
            latent, posterior = self.vae.encode(batch, sample_posterior=sample_posterior)
        
        print(f"Encoded:  {latent.feats.shape} features at {latent.coords.shape[0]} locations")
        
        return latent, posterior
    
    def decode(self, latent_sparse_tensor, mc_threshold=0.0, return_sparse_sdf=False):
        """Decode latent to mesh or sparse SDF."""
        with torch.no_grad():
            reconst_x = self.vae.decoder(latent_sparse_tensor, return_feat=False)
        
        print(f"Decoded: {reconst_x.feats.shape[0]} sparse SDF points")
        
        if return_sparse_sdf:
            return reconst_x.feats.cpu().numpy(), reconst_x.coords[:, 1:].cpu().numpy()
        else:
            mesh = self._sparse_to_mesh(reconst_x, VOXEL_GRID_SIZE, mc_threshold)
            print(f"Extracted mesh: {len(mesh.vertices)} vertices")
            return mesh
    
    def _sparse_to_mesh(self, reconst_x, voxel_resolution, mc_threshold):
        """Convert sparse SDF to mesh."""  
        sparse_logits = reconst_x.feats.float()
        sparse_index = reconst_x.coords
        
        batch_size = int(sparse_index[: , 0].max().cpu().numpy() + 1)
        
        meshes = []
        for i in range(batch_size):
            idx = sparse_index[: , 0] == i
            sparse_logits_i = sparse_logits[idx].squeeze(-1).cpu()
            sparse_index_i = sparse_index[idx][: , 1:].cpu()
            
            # Create dense grid
            occ = torch.zeros((voxel_resolution), dtype=torch.float32)
            occ[sparse_index_i[:, 0], sparse_index_i[:, 1], sparse_index_i[:, 2]] = sparse_logits_i
            
            # Marching cubes
            vertices, faces, _, _ = measure.marching_cubes(
                occ.numpy(),
                level=mc_threshold,
                method="lewiner"
            )
            
            # Normalize to [-1, 1]
            vertices = vertices / voxel_resolution * 2 - 1
            meshes.append(trimesh.Trimesh(vertices, faces))
        
        return meshes[0] if len(meshes) == 1 else meshes
    
    def latent_to_mesh(self, latent_feats, latent_coords, mc_threshold=0.0):
        """Convert raw latent features to mesh (for diffusion model output)."""
        import direct3d_s2.modules.sparse as sp
        
        # Convert to tensors
        if isinstance(latent_feats, np.ndarray):
            latent_feats = torch.from_numpy(latent_feats)
        if isinstance(latent_coords, np.ndarray):
            latent_coords = torch.from_numpy(latent_coords)
        
        latent_feats = latent_feats.to(dtype=self.vae_dtype, device=self.device)
        latent_coords = latent_coords.to(device=self.device).long()
        
        # Add batch index if needed
        if latent_coords.shape[-1] == 3:
            batch_idx = torch.zeros(len(latent_coords), 1, dtype=torch.long, device=self.device)
            latent_coords = torch.cat([batch_idx, latent_coords], dim=-1)
        
        # Create SparseTensor
        latent_sparse = sp.SparseTensor(latent_feats, latent_coords)
        
        # Decode
        return self.decode(latent_sparse, mc_threshold=mc_threshold)
    
    def encode_decode_roundtrip(self, sparse_occ, sparse_coords, mc_threshold=0.0):
        """
        Complete encode-decode roundtrip for testing. 
        
        Args:
            sparse_occ: Input occupancy values
            sparse_coords: Input coordinates
            mc_threshold: Marching cubes threshold
        
        Returns:
            mesh: Reconstructed mesh
            latent: Latent representation (for inspection)
        """
        # Encode
        latent, posterior = self.encode(sparse_occ, sparse_coords, sample_posterior=False)
        
        # Decode
        mesh = self.decode(latent, mc_threshold=mc_threshold, return_sparse_sdf=False)
        
        return mesh, latent


def _coords_to_flat_index(coords: torch.Tensor, shape_xyz: Tuple[int, int, int]) -> torch.Tensor:
    x_dim, y_dim, z_dim = shape_xyz
    return coords[:, 0] * (y_dim * z_dim) + coords[:, 1] * z_dim + coords[:, 2]


def convert_sparse_features_to_dense_3d_grid(
    feats: torch.Tensor,
    coords: torch.Tensor,
    shape_xyz: Tuple[int, int, int],
) -> torch.Tensor:
    """
    Convert sparse features + XYZ coords to a dense grid.

    Returns:
        dense: (C, X, Y, Z)
    """
    device = feats.device
    dtype = feats.dtype
    channels = feats.shape[1]
    x_dim, y_dim, z_dim = shape_xyz

    dense = torch.zeros((channels, x_dim, y_dim, z_dim), device=device, dtype=dtype)

    if coords.numel() == 0:
        return dense

    coords = coords.long()
    valid = (
        (coords[:, 0] >= 0) & (coords[:, 0] < x_dim) &
        (coords[:, 1] >= 0) & (coords[:, 1] < y_dim) &
        (coords[:, 2] >= 0) & (coords[:, 2] < z_dim)
    )
    coords = coords[valid]
    feats = feats[valid]
    if coords.numel() == 0:
        raise ValueError("All coordinates are out of bounds after filtering. Check the input coords and shape_xyz.")

    flat = _coords_to_flat_index(coords, shape_xyz)
    dense_flat = dense.view(channels, -1)
    dense_flat.scatter_add_(1, flat.unsqueeze(0).expand(channels, -1), feats.t())

    counts = torch.zeros((1, dense_flat.shape[1]), device=device, dtype=dtype)
    counts.scatter_add_(1, flat.unsqueeze(0), torch.ones((1, flat.shape[0]), device=device, dtype=dtype))
    counts = counts.clamp(min=1.0)
    dense_flat = dense_flat / counts

    dense = dense_flat.view(channels, x_dim, y_dim, z_dim)
    return dense


def _sparse_logits_to_dense_xyz(coords_xyz, logits, shape_xyz, threshold=0.5):
    """Convert sparse logits + XYZ coords to a dense XYZ occupancy grid."""
    dense = np.zeros(shape_xyz, dtype=np.uint8)
    if coords_xyz.size == 0:
        return dense
    coords_xyz = coords_xyz.astype(np.int64)
    if logits.ndim > 1:
        logits = logits.reshape(-1)
    valid = (
        (coords_xyz[:, 0] >= 0) & (coords_xyz[:, 0] < shape_xyz[0]) &
        (coords_xyz[:, 1] >= 0) & (coords_xyz[:, 1] < shape_xyz[1]) &
        (coords_xyz[:, 2] >= 0) & (coords_xyz[:, 2] < shape_xyz[2])
    )
    # if not valid.all():
        # raise ValueError("Some coordinates are out of bounds. Check your model output and voxel grid size.")
    coords_xyz = coords_xyz[valid]
    logits = logits[valid]
    if coords_xyz.size == 0:
        return dense
    probs = 1.0 / (1.0 + np.exp(-logits))
    occupied = probs >= threshold
    if occupied.any():
        occ_coords = coords_xyz[occupied]
        dense[occ_coords[:, 0], occ_coords[:, 1], occ_coords[:, 2]] = 1
    return dense


def run_test_split_inference(
    cfg,
    checkpoint_path,
    device="cuda",
    threshold=0.5,
    output_dir="outputs/vae_reconstructions",
):
    print("Running inference on original test split...")
    dataset = NiftiSegOccupancyDatasetSparse(
        cfg=cfg,
        split="test",
        augment=False,
    )
    vae_wrapper = SparseVAEWrapper(
        device=device,
        checkpoint_path=checkpoint_path,
    )

    per_case = []
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for idx in range(len(dataset)):
        sample = dataset[idx]
        filename = sample["filename"]
        sparse_coords = sample["coords"]
        sparse_occ = sample["sparse_occupancy"]

        latent, _ = vae_wrapper.encode(sparse_occ, sparse_coords, sample_posterior=False)
        reconst_logits, reconst_coords = vae_wrapper.decode(
            latent, mc_threshold=0.0, return_sparse_sdf=True
        )

        # We get the dense ground truth directly from the filename and the original location
        gt_nii = nib.load(os.path.join(cfg.data.processed_dir_isotropic_cropped, os.path.basename(filename)))
        gt_dense = gt_nii.get_fdata().astype(np.uint8).transpose(2, 1, 0)  # Previous working semantics: convert to model XYZ frame.
        # gt_dense = gt_nii.get_fdata().astype(np.uint8)  # Native-array semantics; keep disabled for compatibility with the good VAE run.
        
        pred_dense = _sparse_logits_to_dense_xyz(
            reconst_coords, reconst_logits, gt_dense.shape, threshold=threshold
        )

        # GT spacing reversed to match the transposed model XYZ frame.
        per_case.append(compute_case_metrics(pred_dense, gt_dense, spacing=gt_nii.header.get_zooms()[:3][::-1]))

        safe_name = Path(os.path.basename(filename)).name.replace(".nii.gz", "")
        pred_zyx = pred_dense.transpose(2, 1, 0)
        gt_zyx = gt_dense.transpose(2, 1, 0)
        # pred_zyx = pred_dense
        # gt_zyx = gt_dense
        affine = np.eye(4, dtype=np.float32)
        nib.save(nib.Nifti1Image(pred_zyx.astype(np.uint8), affine), output_dir / f"{safe_name}_pred.nii.gz")
        nib.save(nib.Nifti1Image(gt_zyx.astype(np.uint8), affine), output_dir / f"{safe_name}_gt.nii.gz")

        print(f"{filename} | {format_case_metrics(per_case[-1])}")

    summary = summarize_case_metrics(per_case)
    print(f"Mean | {format_case_metrics(summary)}")


# ============================================================================
# Main
# ============================================================================

if __name__ == '__main__':
    cfg = load_config()
    run_test_split_inference(
        cfg=cfg,
        checkpoint_path=os.path.join(PROJECT_ROOT_DIR, cfg.vae_checkpoint),
        device="cuda",
        threshold=0.5,
        output_dir=os.path.join(PROJECT_ROOT_DIR, cfg.vae_reconstruction_dir),
    )
