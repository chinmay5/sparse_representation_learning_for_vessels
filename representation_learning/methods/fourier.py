"""
Fourier positional encoding of normalised xyz coordinates for the graph / token inputs (in memory, the caches keep the
normalised coordinates).

fourier_encode, for (N, 3) coordinates: angles = coordinate * pi * 2**k for k = 0 .. num_frequencies - 1, shape (N, 3, F); cat(sin(angles), cos(angles))
on the last dimension gives (N, 3, 2F); flattening gives (N, 6F), per axis first the F sines, then the F cosines.

replace_xyz_with_fourier swaps the 3 xyz columns of the node / token features x of every Data for the 6F Fourier columns:
    Voreen graphs     x = [xyz / volume size, degree]         ->  [fourier(xyz), degree]
    SparseVAE tokens  x = [latent channels, xyz / grid size]  ->  [latent channels, fourier(xyz)]
"""
import torch


def fourier_encode(coords, num_frequencies):
    """(N, 3) coordinates in [0, 1) -> (N, 6 * num_frequencies) features."""
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError(f"coords must have shape (N, 3), got {tuple(coords.shape)}")
    if coords.min() < 0 or coords.max() >= 1:
        raise ValueError(f"coords must lie in [0, 1), got range [{coords.min().item()}, {coords.max().item()}]")
    frequencies = torch.pi * 2.0 ** torch.arange(num_frequencies, dtype=torch.float32)
    angles = coords.float().unsqueeze(-1) * frequencies
    return torch.cat((angles.sin(), angles.cos()), dim=-1).flatten(1)


def replace_xyz_with_fourier(data_list, xyz_first, num_frequencies):
    """
    Sets x = [columns before xyz, fourier(xyz), columns after xyz] on every Data of the list (in place); the xyz columns
    are the first three of x if xyz_first (graphs), else the last three (tokens).
    """
    for data in data_list:
        start = 0 if xyz_first else data.x.shape[1] - 3
        before, xyz, after = data.x[:, :start], data.x[:, start : start + 3], data.x[:, start + 3 :]
        data.x = torch.cat([before, fourier_encode(xyz, num_frequencies), after], dim=1)
    return data_list
