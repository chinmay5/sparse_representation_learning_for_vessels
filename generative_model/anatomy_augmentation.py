"""
Anatomy augmentation for sparse voxel sets (CPU or GPU tensors): a smooth elastic
deformation plus a left-right flip. The diffusion pipelines (generative_model/ and
dense_conv_baseline/) precompute a fixed number of augmented copies of every
training scan with it, configured by the project config's `anatomy_augmentation`.

One augmented copy of a voxel set:

  1. Left-right flip with probability `flip_prob`, mirrored about the foreground
     bounding-box centre on `lr_axis` (x' = min + max - x), exact in integers.
     `augment_copy` flips only datasets whose anatomy is roughly left-right
     symmetric (`flip_datasets`, e.g. brain vessels), never lungs or airways.
     All train scans store native NIfTI axis 0 as L/R (nib.aff2axcodes gives LPS,
     RAS, LAS or LAI), and voxel_dataset transposes native arrays by (2, 1, 0),
     so L/R is model XYZ axis 2.
  2. Elastic deformation d(u): control-point displacements ~ N(0, displacement_std^2)
     per component, clipped to +-max_displacement, on a regular grid every
     `control_spacing` voxels, interpolated by a cubic B-spline. The B-spline
     weights are non-negative and sum to 1, so |d_c(u)| <= max_displacement
     everywhere. Control displacements below ~0.4 x spacing keep a cubic B-spline
     deformation invertible (Choi & Lee, 2000).
  3. Inverse nearest-neighbour resampling, as in invariant_models.rotation.rotate_sparse_inverse:
     output cell u is occupied iff round(u + d(u)) is an occupied source voxel
     (forward splatting would leave holes). d is evaluated densely over the source
     bounding box expanded by ceil(max_displacement) + 1 and clipped to the grid.
     This is complete: an occupied u has |u_c - round(u_c + d_c(u))| <=
     max_displacement + 1/2, so it lies inside that box. Out-of-grid cells are dropped.

Determinism: each copy has its own seed from the base seed, a CRC32 of the scan's
basename (stable across processes, unlike Python's hash()) and the copy index,
and all random draws use a local CPU torch.Generator. The transform maths runs in
float64 with elementwise operations in a fixed order (no matmul or reductions),
so CPU and GPU give identical voxel sets.
"""
import math
import os
import zlib
from typing import Iterator, Sequence, Tuple

import torch

# Output-region rows along X evaluated at once; bounds the float64 field memory.
_SLAB_SIZE = 16


def copy_seed(base_seed: int, filename: str, copy_index: int) -> int:
    """Stable seed of augmented copy `copy_index` of the scan `filename`."""
    return zlib.crc32(f"{int(base_seed)}:{os.path.basename(filename)}:{int(copy_index)}".encode())


# ---------------------------------------------------------------------------
# Cubic B-spline displacement field
# ---------------------------------------------------------------------------

def _control_displacements(
    shape_xyz: Sequence[int],
    spacing: int,
    std: float,
    max_displacement: float,
    generator: torch.Generator,
) -> torch.Tensor:
    """(3, Gx, Gy, Gz) float64 CPU control displacements covering the whole grid."""
    sizes = [(int(extent) - 1) // spacing + 4 for extent in shape_xyz]
    displacements = torch.randn((3, *sizes), generator=generator, dtype=torch.float64) * std
    return displacements.clamp_(-max_displacement, max_displacement)


def _bspline_taps(start: int, stop: int, spacing: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Cubic B-spline taps of grid positions start .. stop - 1 along one axis:
    (L,) int64 index of the first of four control points and (L, 4) float64
    weights. Control point i sits at position (i - 1) * spacing. Always computed
    on the CPU, so every device gets identical weights.
    """
    positions = torch.arange(start, stop, dtype=torch.int64)
    first = positions // spacing
    t = (positions % spacing).to(torch.float64) / spacing
    weights = torch.stack(
        [
            (1 - t) ** 3 / 6,
            (3 * t ** 3 - 6 * t ** 2 + 4) / 6,
            (-3 * t ** 3 + 3 * t ** 2 + 3 * t + 1) / 6,
            t ** 3 / 6,
        ],
        dim=1,
    )
    return first, weights


def _contract(values: torch.Tensor, first: torch.Tensor, weights: torch.Tensor, dim: int) -> torch.Tensor:
    """Interpolate control values along `dim`, summing the four taps in a fixed order."""
    shape = [1] * values.dim()
    shape[dim] = -1
    result = None
    for tap in range(4):
        term = values.index_select(dim, first + tap) * weights[:, tap].view(shape)
        result = term if result is None else result + term
    return result


def _displacement_slabs(
    control: torch.Tensor,
    spacing: int,
    lo: Sequence[int],
    hi: Sequence[int],
) -> Iterator[Tuple[int, torch.Tensor]]:
    """
    Evaluate the displacement field over the box [lo, hi) of grid cells, in slabs
    along X. Yields (X offset into the box, (3, sx, Ly, Lz) float64 field).
    Separable: Z and Y are contracted once for the whole box, X per slab.
    """
    device = control.device
    taps = [
        tuple(tensor.to(device) for tensor in _bspline_taps(start, stop, spacing))
        for start, stop in zip(lo, hi)
    ]
    partial = _contract(_contract(control, *taps[2], dim=3), *taps[1], dim=2)
    first_x, weights_x = taps[0]
    for start in range(0, hi[0] - lo[0], _SLAB_SIZE):
        stop = min(start + _SLAB_SIZE, hi[0] - lo[0])
        yield start, _contract(partial, first_x[start:stop], weights_x[start:stop], dim=1)


# ---------------------------------------------------------------------------
# Augmentation
# ---------------------------------------------------------------------------

@torch.no_grad()
def augment_sparse(
    coords: torch.Tensor,
    shape_xyz: Sequence[int],
    seed: int,
    *,
    control_spacing: int,
    displacement_std: float,
    max_displacement: float,
    flip_prob: float,
    lr_axis: int,
) -> torch.Tensor:
    """
    Flip and elastically deform one non-empty voxel set (see the module docstring).

    Args:
        coords: (N, 3) integer voxel coords in model XYZ inside [0, shape_xyz).
        shape_xyz: per-axis grid extents (X, Y, Z); output cells stay inside.
        seed: seed of the local generator; draws the flip, then the control grid.

    Returns:
        (M, 3) lexicographically sorted coords of the augmented set, with the
        dtype and device of `coords`.
    """
    device = coords.device
    extents = [int(extent) for extent in shape_xyz]
    generator = torch.Generator().manual_seed(int(seed))
    flip = torch.rand((), generator=generator, dtype=torch.float64).item() < flip_prob
    control = _control_displacements(
        extents, control_spacing, displacement_std, max_displacement, generator
    ).to(device)

    source = coords.to(torch.int64, copy=True)  # the flip below must not modify the caller's coords
    source_min = source.min(dim=0).values
    source_max = source.max(dim=0).values
    if flip:
        source[:, lr_axis] = source_min[lr_axis] + source_max[lr_axis] - source[:, lr_axis]

    # Source occupancy over its bounding box, for direct lookups.
    box = (source_max - source_min + 1).tolist()
    occupied = torch.zeros(box, dtype=torch.bool, device=device)
    local = source - source_min
    occupied[local[:, 0], local[:, 1], local[:, 2]] = True

    margin = math.ceil(max_displacement) + 1
    lo = [max(int(value) - margin, 0) for value in source_min.tolist()]
    hi = [min(int(value) + margin + 1, extent) for value, extent in zip(source_max.tolist(), extents)]
    positions = [
        torch.arange(start, stop, device=device, dtype=torch.float64).view(view)
        for start, stop, view in zip(lo, hi, ((-1, 1, 1), (1, -1, 1), (1, 1, -1)))
    ]

    outputs = []
    for offset, field in _displacement_slabs(control, control_spacing, lo, hi):
        rows = slice(offset, offset + field.shape[1])
        # Backward warp: local source index of every output cell in the slab.
        lookup = [
            torch.round(positions[0][rows] + field[0]).to(torch.int64) - source_min[0],
            torch.round(positions[1] + field[1]).to(torch.int64) - source_min[1],
            torch.round(positions[2] + field[2]).to(torch.int64) - source_min[2],
        ]
        inside = (lookup[0] >= 0) & (lookup[0] < box[0])
        for axis in (1, 2):
            inside &= (lookup[axis] >= 0) & (lookup[axis] < box[axis])
        lookup = [torch.where(inside, index, 0) for index in lookup]
        hit = inside & occupied[lookup[0], lookup[1], lookup[2]]
        start = torch.tensor([lo[0] + offset, lo[1], lo[2]], device=device)
        outputs.append(torch.nonzero(hit) + start)
    return torch.cat(outputs).to(coords.dtype)


def augment_copy(
    coords: torch.Tensor,
    shape_xyz: Sequence[int],
    filename: str,
    copy_index: int,
    config,
) -> torch.Tensor:
    """
    Augmented copy `copy_index` (1-based) of the scan `filename`, using the project's
    `anatomy_augmentation`. Only scans of a dataset in `flip_datasets` (the basename's
    prefix before the first "_") can be flipped; the others keep flip_prob 0.
    """
    dataset = os.path.basename(filename).split("_")[0]
    return augment_sparse(
        coords,
        shape_xyz,
        copy_seed(config.seed, filename, copy_index),
        control_spacing=int(config.control_spacing),
        displacement_std=float(config.displacement_std),
        max_displacement=float(config.max_displacement),
        flip_prob=float(config.flip_prob) if dataset in config.flip_datasets else 0.0,
        lr_axis=int(config.lr_axis),
    )
