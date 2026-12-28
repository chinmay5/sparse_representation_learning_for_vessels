"""
Voreen vessel graph of one segmentation.

Voreen writes `<stem>_graph.vtp`: a PolyData whose points are centerline points and whose lines are 2-point segments
with per-segment cell data (avg_radius, min_radius, max_radius). The point coordinates are NIfTI world coordinates in
mm: world = affine @ (i, j, k, 1) with (i, j, k) the indices of the NIfTI data array as stored, which is (Z, Y, X) for
the cropped masks (representation_learning/datasets/common.py load_seg_xyz transposes it to (X, Y, Z)).
    graph_vtp_path : Is used for locating the graph file of a mask.
    read_vtp : Is used for reading the points, segments and segment radii.
    world_to_voxel_xyz : Is used for mapping graph points into the (X, Y, Z) voxel frame of the dataset masks.
    simplified_edges : Is used for dropping self-loops and duplicate segments.
    build_graph_data : Is used for the torch_geometric Data of one case.
"""
import os

import nibabel as nib
import numpy as np
import pyvista
import torch
from torch_geometric.data import Data
from torch_geometric.utils import degree, remove_self_loops, to_undirected

EDGE_FEATURE_NAMES = ("avg_radius", "max_radius")
NUM_NODE_FEATURES = 4  # normalised voxel x, y, z and node degree
AVG_RADIUS_COLUMN = EDGE_FEATURE_NAMES.index("avg_radius")  # column of edge_attr


def graph_vtp_path(graph_dir, mask_basename):
    """`<name>.nii.gz` -> <graph_dir>/<name>_graph.vtp."""
    stem = mask_basename[: -len(".nii.gz")]
    return os.path.join(graph_dir, f"{stem}_graph.vtp")


def read_vtp(vtp_path):
    """(points (N,3) float64 world mm, segments (E,2) int64 point indices, radii (E,2) float32 avg / max radius)."""
    mesh = pyvista.read(vtp_path)
    lines = mesh.lines.reshape(-1, 3)
    if lines.shape[0] != mesh.n_cells or not np.all(lines[:, 0] == 2):
        raise ValueError(f"{vtp_path}: expected only 2-point line cells")
    points = np.asarray(mesh.points, dtype=np.float64)
    segments = lines[:, 1:].astype(np.int64)
    radii = np.stack([mesh.cell_data[name] for name in EDGE_FEATURE_NAMES], axis=1).astype(np.float32)
    return points, segments, radii


def world_to_voxel_xyz(points_world, mask_path):
    """
    Continuous voxel coordinates (N,3) in the (X, Y, Z) frame of load_seg_xyz for world points in mm: the inverse of
    the mask's NIfTI affine gives the stored (Z, Y, X) array indices, which are reversed to (X, Y, Z).
    """
    affine = nib.load(mask_path).affine
    homogeneous = np.concatenate([points_world, np.ones((len(points_world), 1))], axis=1)
    stored_indices = (np.linalg.inv(affine) @ homogeneous.T).T[:, :3]
    return stored_indices[:, ::-1].copy()


def simplified_edges(segments, radii, num_nodes):
    """
    Undirected edge_index (2,2E') and edge_attr (2E',2) without self-loops and duplicate segments (duplicates keep
    the elementwise minimum of their radii), both directions of every edge present.
    """
    edge_index = torch.as_tensor(segments.T, dtype=torch.long)
    edge_attr = torch.as_tensor(radii, dtype=torch.float32)
    edge_index, edge_attr = remove_self_loops(edge_index, edge_attr)
    return to_undirected(edge_index, edge_attr, num_nodes=num_nodes, reduce="min")


def build_graph_data(vtp_path, mask_path, volume_size_xyz):
    """
    Data with x = [voxel xyz / volume_size_xyz, degree], edge_index, edge_attr = [avg_radius, max_radius] (non-finite
    radii set to 0) and pos = voxel xyz. The mask frame and normalisation are those of the SparseVAE tokens (latent
    coordinate / latent grid size = voxel coordinate / volume size).
    """
    points, segments, radii = read_vtp(vtp_path)
    voxel_xyz = torch.as_tensor(world_to_voxel_xyz(points, mask_path), dtype=torch.float32)
    edge_index, edge_attr = simplified_edges(segments, radii, num_nodes=len(points))
    edge_attr = torch.nan_to_num(edge_attr, nan=0.0, posinf=0.0, neginf=0.0)
    normalised_xyz = voxel_xyz / torch.as_tensor(volume_size_xyz, dtype=torch.float32)
    node_degree = degree(edge_index[0], num_nodes=len(points)).unsqueeze(1)
    return Data(
        x=torch.cat([normalised_xyz, node_degree], dim=1),
        edge_index=edge_index,
        edge_attr=edge_attr,
        pos=voxel_xyz,
    )
