from typing import Dict, List, Optional, Tuple, Union
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
import trimesh
from skimage import measure

from ...modules import sparse as sp
from ...modules.utils import convert_module_to_f16, convert_module_to_f32
from .distributions import DiagonalGaussianDistribution


def _stage_channels(model_channels: int, downsample_levels: int, first_stage_channels: int) -> List[int]:
    if downsample_levels < 1:
        raise ValueError(f"downsample_levels must be >= 1, got {downsample_levels}")

    channels = [first_stage_channels]
    for _ in range(downsample_levels):
        channels.append(channels[-1] * 2)
    channels[-1] = model_channels
    print(f"No-transformer stage channels: {channels}")
    return channels


class SparseDownBlock3d(nn.Module):
    def __init__(
        self,
        channels: int,
        out_channels: Optional[int] = None,
        num_groups: int = 16,
        use_checkpoint: bool = False,
    ):
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels
        self.act_layers = nn.Sequential(
            sp.SparseGroupNorm16(num_groups, channels),
            sp.SparseSiLU(),
        )
        self.down = sp.SparseDownsample(2)
        self.out_layers = nn.Sequential(
            sp.SparseConv3d(channels, self.out_channels, 3, padding=1),
            sp.SparseGroupNorm16(num_groups, self.out_channels),
            sp.SparseSiLU(),
            sp.SparseConv3d(self.out_channels, self.out_channels, 3, padding=1),
        )
        if self.out_channels == channels:
            self.skip_connection = nn.Identity()
        else:
            self.skip_connection = sp.SparseConv3d(channels, self.out_channels, 1)
        self.use_checkpoint = use_checkpoint

    def _forward(self, x: sp.SparseTensor) -> sp.SparseTensor:
        h = self.act_layers(x)
        h = self.down(h)
        x = self.down(x)
        h = self.out_layers(h)
        h = h + self.skip_connection(x)
        return h

    def forward(self, x: sp.SparseTensor) -> sp.SparseTensor:
        if self.use_checkpoint:
            return torch.utils.checkpoint.checkpoint(self._forward, x, use_reentrant=False)
        return self._forward(x)


class SparseSubdivideBlock3d(nn.Module):
    def __init__(
        self,
        channels: int,
        out_channels: Optional[int] = None,
        use_checkpoint: bool = False,
    ):
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels
        self.use_checkpoint = use_checkpoint
        self.act_layers = nn.Sequential(
            sp.SparseConv3d(channels, self.out_channels, 3, padding=1),
            sp.SparseSiLU(),
        )
        self.sub = sp.SparseSubdivide()
        self.out_layers = nn.Sequential(
            sp.SparseConv3d(self.out_channels, self.out_channels, 3, padding=1),
            sp.SparseSiLU(),
        )

    def _forward(self, x: sp.SparseTensor) -> sp.SparseTensor:
        h = self.act_layers(x)
        h = self.sub(h)
        h = self.out_layers(h)
        return h

    def forward(self, x: sp.SparseTensor) -> sp.SparseTensor:
        if self.use_checkpoint:
            return torch.utils.checkpoint.checkpoint(self._forward, x, use_reentrant=False)
        return self._forward(x)


class SparseNoTransformerEncoder(nn.Module):
    def __init__(
        self,
        *,
        resolution: int,
        model_channels: int,
        latent_channels: int,
        use_fp16: bool = False,
        use_checkpoint: bool = False,
        downsample_levels: int = 3,
        first_stage_channels: int = 16,
    ):
        super().__init__()
        self.resolution = resolution
        self.model_channels = model_channels
        self.latent_channels = latent_channels
        self.use_fp16 = use_fp16
        self.use_checkpoint = use_checkpoint
        self.downsample_levels = int(downsample_levels)
        self.dtype = torch.float16 if use_fp16 else torch.float32

        stage_channels = _stage_channels(model_channels, self.downsample_levels, first_stage_channels)
        self.stage_channels = stage_channels
        self.input_layer1 = sp.SparseLinear(1, stage_channels[0])
        self.downsample = nn.ModuleList(
            [
                SparseDownBlock3d(
                    channels=stage_channels[i],
                    out_channels=stage_channels[i + 1],
                    use_checkpoint=use_checkpoint,
                )
                for i in range(len(stage_channels) - 1)
            ]
        )
        self.out_layer = sp.SparseLinear(model_channels, 2 * latent_channels)
        self.initialize_weights()
        if use_fp16:
            self.convert_to_fp16()

    def initialize_weights(self) -> None:
        nn.init.constant_(self.out_layer.weight, 0)
        nn.init.constant_(self.out_layer.bias, 0)

    def convert_to_fp16(self) -> None:
        self.apply(convert_module_to_f16)

    def convert_to_fp32(self) -> None:
        self.apply(convert_module_to_f32)

    def normalized_features(self, x: sp.SparseTensor, factor: float = None) -> sp.SparseTensor:
        """The tokens after the last downsample block and the parameter-free layer norm, i.e. the input of out_layer."""
        x = self.input_layer1(x)
        for block in self.downsample:
            x = block(x)
        h = x.type(self.dtype)
        return h.replace(F.layer_norm(h.feats, h.feats.shape[-1:]))

    def forward(self, x: sp.SparseTensor, factor: float = None) -> sp.SparseTensor:
        return self.out_layer(self.normalized_features(x, factor))


class SparseNoTransformerOccupancyDecoder(nn.Module):
    def __init__(
        self,
        *,
        resolution: int,
        model_channels: int,
        latent_channels: int,
        out_channels: int = 1,
        use_fp16: bool = False,
        use_checkpoint: bool = False,
        chunk_size: int = 1,
        downsample_levels: int = 3,
        first_stage_channels: int = 16,
    ):
        super().__init__()
        self.resolution = resolution
        self.model_channels = model_channels
        self.latent_channels = latent_channels
        self.out_channels = out_channels
        self.use_fp16 = use_fp16
        self.use_checkpoint = use_checkpoint
        self.chunk_size = chunk_size
        self.downsample_levels = int(downsample_levels)
        self.dtype = torch.float16 if use_fp16 else torch.float32

        stage_channels = _stage_channels(model_channels, self.downsample_levels, first_stage_channels)
        decoder_channels = list(reversed(stage_channels))
        self.final_channels = decoder_channels[-1]
        self.input_layer = sp.SparseLinear(latent_channels, model_channels)
        self.upsample = nn.ModuleList(
            [
                SparseSubdivideBlock3d(
                    channels=decoder_channels[i],
                    out_channels=decoder_channels[i + 1],
                    use_checkpoint=use_checkpoint,
                )
                for i in range(len(decoder_channels) - 1)
            ]
        )
        self.out_layer = sp.SparseLinear(self.final_channels, self.out_channels)
        self.out_active = sp.SparseActivation(nn.Identity())
        self.initialize_weights()
        if use_fp16:
            self.convert_to_fp16()

    def initialize_weights(self) -> None:
        nn.init.constant_(self.out_layer.weight, 0)
        nn.init.constant_(self.out_layer.bias, 0)

    def convert_to_fp16(self) -> None:
        self.apply(convert_module_to_f16)

    def convert_to_fp32(self) -> None:
        self.apply(convert_module_to_f32)

    @torch.no_grad()
    def split_for_meshing(self, x: sp.SparseTensor, chunk_size=4, padding=4):
        sub_resolution = self.resolution // chunk_size
        upsample_ratio = 2 ** len(self.upsample)
        assert sub_resolution % padding == 0
        out = []

        for i in range(chunk_size):
            for j in range(chunk_size):
                for k in range(chunk_size):
                    start_x = max(0, i * sub_resolution - padding)
                    end_x = min((i + 1) * sub_resolution + padding, self.resolution)
                    start_y = max(0, j * sub_resolution - padding)
                    end_y = min((j + 1) * sub_resolution + padding, self.resolution)
                    start_z = max(0, k * sub_resolution - padding)
                    end_z = min((k + 1) * sub_resolution + padding, self.resolution)

                    orig_start_x = i * sub_resolution
                    orig_end_x = (i + 1) * sub_resolution
                    orig_start_y = j * sub_resolution
                    orig_end_y = (j + 1) * sub_resolution
                    orig_start_z = k * sub_resolution
                    orig_end_z = (k + 1) * sub_resolution

                    mask = torch.logical_and(
                        torch.logical_and(
                            torch.logical_and(x.coords[:, 1] >= start_x, x.coords[:, 1] < end_x),
                            torch.logical_and(x.coords[:, 2] >= start_y, x.coords[:, 2] < end_y),
                        ),
                        torch.logical_and(x.coords[:, 3] >= start_z, x.coords[:, 3] < end_z),
                    )

                    if mask.sum() > 0:
                        coords = x.coords[mask].clone()
                        coords[:, 1:] = coords[:, 1:] - torch.tensor(
                            [start_x, start_y, start_z],
                            device=coords.device,
                        ).view(1, 3)

                        chunk_tensor = sp.SparseTensor(x.feats[mask], coords)
                        # 'original' is the exclusive [start, end) fine-grid range covered by this
                        # tile: coarse index p subdivides into fine indices [p*r, (p+1)*r), so the
                        # tile's fine-grid end is exactly orig_end*upsample_ratio (NOT
                        # orig_end*upsample_ratio + (upsample_ratio - 1), which would reach one
                        # full upsample_ratio block into the next tile and, since chunks are
                        # concatenated without deduplication, silently duplicate that shared
                        # boundary strip in the output).
                        chunk_tensor.bounds = {
                            "original": (
                                orig_start_x * upsample_ratio,
                                orig_end_x * upsample_ratio,
                                orig_start_y * upsample_ratio,
                                orig_end_y * upsample_ratio,
                                orig_start_z * upsample_ratio,
                                orig_end_z * upsample_ratio,
                            ),
                            "offsets": (
                                start_x * upsample_ratio,
                                start_y * upsample_ratio,
                                start_z * upsample_ratio,
                            ),
                        }
                        out.append(chunk_tensor)

                    del mask
                    torch.cuda.empty_cache()
        return out

    @torch.no_grad()
    def split_single_chunk(self, x: sp.SparseTensor, chunk_size=4, padding=4):
        """
        Pick one training chunk placed around a randomly chosen active latent site, so it always
        contains data and can reach the whole latent extent. Because the site is picked uniformly
        over all active sites in the batch, denser samples and regions are picked more often.
        """
        sub_resolution = self.resolution // chunk_size
        upsample_ratio = 2 ** len(self.upsample)
        assert sub_resolution % padding == 0

        anchor_x, anchor_y, anchor_z = x.coords[random.randrange(x.coords.shape[0]), 1:].tolist()
        orig_start_x = random.randint(max(0, anchor_x - sub_resolution + 1), anchor_x)
        orig_end_x = orig_start_x + sub_resolution
        orig_start_y = random.randint(max(0, anchor_y - sub_resolution + 1), anchor_y)
        orig_end_y = orig_start_y + sub_resolution
        orig_start_z = random.randint(max(0, anchor_z - sub_resolution + 1), anchor_z)
        orig_end_z = orig_start_z + sub_resolution
        # Padded boundaries (ends past the latent extent are harmless: the caller's mask
        # only selects existing sites)
        start_x = max(0, orig_start_x - padding)
        end_x = orig_end_x + padding
        start_y = max(0, orig_start_y - padding)
        end_y = orig_end_y + padding
        start_z = max(0, orig_start_z - padding)
        end_z = orig_end_z + padding

        # See split_for_meshing's 'original' comment: the fine-grid end is exactly
        # orig_end * upsample_ratio (exclusive), not + (upsample_ratio - 1).
        bounds = {
            "original": (
                orig_start_x * upsample_ratio,
                orig_end_x * upsample_ratio,
                orig_start_y * upsample_ratio,
                orig_end_y * upsample_ratio,
                orig_start_z * upsample_ratio,
                orig_end_z * upsample_ratio,
            ),
            "start": (start_x, end_x, start_y, end_y, start_z, end_z),
            "offsets": (
                start_x * upsample_ratio,
                start_y * upsample_ratio,
                start_z * upsample_ratio,
            ),
        }
        return bounds

    def forward_single_chunk(self, x: sp.SparseTensor, padding=4):
        bounds = self.split_single_chunk(x, self.chunk_size, padding=padding)

        start_x, end_x, start_y, end_y, start_z, end_z = bounds["start"]
        mask = torch.logical_and(
            torch.logical_and(
                torch.logical_and(x.coords[:, 1] >= start_x, x.coords[:, 1] < end_x),
                torch.logical_and(x.coords[:, 2] >= start_y, x.coords[:, 2] < end_y),
            ),
            torch.logical_and(x.coords[:, 3] >= start_z, x.coords[:, 3] < end_z),
        )

        coords = x.coords.clone()
        coords[:, 1:] = coords[:, 1:] - torch.tensor(
            [start_x, start_y, start_z],
            device=coords.device,
        ).view(1, 3)

        chunk = sp.SparseTensor(x.feats[mask], coords[mask])
        chunk_result = self.upsamples(chunk)
        coords = chunk_result.coords.clone()

        offsets = torch.tensor(bounds["offsets"], device=coords.device).view(1, 3)
        coords[:, 1:] = coords[:, 1:] + offsets

        original = bounds["original"]
        within_bounds = torch.logical_and(
            torch.logical_and(
                torch.logical_and(coords[:, 1] >= original[0], coords[:, 1] < original[1]),
                torch.logical_and(coords[:, 2] >= original[2], coords[:, 2] < original[3]),
            ),
            torch.logical_and(coords[:, 3] >= original[4], coords[:, 3] < original[5]),
        )

        final_coords = coords[within_bounds]
        final_feats = chunk_result.feats[within_bounds]
        return sp.SparseTensor(final_feats, final_coords)

    def upsamples(self, x, return_feat: bool = False):
        dtype = x.dtype
        for block in self.upsample:
            x = block(x)
        x = x.type(dtype)
        output = self.out_active(self.out_layer(x))

        if return_feat:
            return output, x
        return output

    def forward(self, x: sp.SparseTensor, factor: float = None, return_feat: bool = False):
        h = self.input_layer(x)
        h = h.type(self.dtype)
        if self.chunk_size <= 1:
            for block in self.upsample:
                h = block(h)
            h = h.type(x.dtype)

            if return_feat:
                return self.out_active(self.out_layer(h)), h

            h = self.out_layer(h)
            h = self.out_active(h)
            return h

        if self.training:
            return self.forward_single_chunk(h)

        batch_size = x.shape[0]
        chunks = self.split_for_meshing(h, chunk_size=self.chunk_size)
        all_coords, all_feats = [], []
        for chunk in chunks:
            chunk_result = self.upsamples(chunk)

            for b in range(batch_size):
                mask = torch.nonzero(chunk_result.coords[:, 0] == b).squeeze(-1)
                if mask.numel() > 0:
                    coords = chunk_result.coords[mask].clone()
                    offsets = torch.tensor(chunk.bounds["offsets"], device=coords.device).view(1, 3)
                    coords[:, 1:] = coords[:, 1:] + offsets

                    bounds = chunk.bounds["original"]
                    within_bounds = torch.logical_and(
                        torch.logical_and(
                            torch.logical_and(coords[:, 1] >= bounds[0], coords[:, 1] < bounds[1]),
                            torch.logical_and(coords[:, 2] >= bounds[2], coords[:, 2] < bounds[3]),
                        ),
                        torch.logical_and(coords[:, 3] >= bounds[4], coords[:, 3] < bounds[5]),
                    )

                    if within_bounds.any():
                        all_coords.append(coords[within_bounds])
                        all_feats.append(chunk_result.feats[mask][within_bounds])

            torch.cuda.empty_cache()

        if not all_coords:
            raise ValueError("No decoded chunks produced output voxels.")
        final_coords = torch.cat(all_coords)
        final_feats = torch.cat(all_feats)
        return sp.SparseTensor(final_feats, final_coords)


class SparseOccupancyNoTransformerVAE(nn.Module):
    def __init__(
        self,
        *,
        embed_dim: int = 0,
        resolution: int = 64,
        model_channels_encoder: int = 512,
        model_channels_decoder: int = 512,
        out_channels: int = 1,
        use_fp16: bool = False,
        use_checkpoint: bool = False,
        chunk_size: int = 1,
        latents_scale: float = 1.0,
        latents_shift: float = 0.0,
        downsample_levels: int = 3,
        first_stage_channels: int = 16,
    ):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.resolution = resolution
        self.latents_scale = latents_scale
        self.latents_shift = latents_shift
        self.downsample_levels = int(downsample_levels)
        self.embed_dim = embed_dim

        self.encoder = SparseNoTransformerEncoder(
            resolution=resolution,
            model_channels=model_channels_encoder,
            latent_channels=embed_dim,
            use_fp16=use_fp16,
            use_checkpoint=use_checkpoint,
            downsample_levels=self.downsample_levels,
            first_stage_channels=first_stage_channels,
        )
        self.decoder = SparseNoTransformerOccupancyDecoder(
            resolution=resolution,
            model_channels=model_channels_decoder,
            latent_channels=embed_dim,
            out_channels=out_channels,
            use_fp16=use_fp16,
            use_checkpoint=use_checkpoint,
            chunk_size=chunk_size,
            downsample_levels=self.downsample_levels,
            first_stage_channels=first_stage_channels,
        )

    def forward(self, batch):
        z, posterior = self.encode(batch)
        reconst_x = self.decoder(z)
        return {"reconst_x": reconst_x, "posterior": posterior}

    def encode(self, batch, sample_posterior: bool = True):
        feat = batch.get("sparse_occupancy", None)
        if feat is None:
            feat = batch.get("sparse_sdf", None)
        if feat is None:
            raise KeyError("Batch must contain 'sparse_occupancy' or 'sparse_sdf'")
        xyz, batch_idx = batch["sparse_index"], batch["batch_idx"]
        if feat.ndim == 1:
            feat = feat.unsqueeze(-1)
        coords = torch.cat([batch_idx.unsqueeze(-1), xyz], dim=-1).int()

        x = sp.SparseTensor(feat, coords)
        h = self.encoder(x, batch.get("factor", None))
        posterior = DiagonalGaussianDistribution(h.feats, feat_dim=1)
        if sample_posterior:
            z = posterior.sample()
        else:
            z = posterior.mode()
        z = h.replace(z)
        return z, posterior

    def decode_mesh(
        self,
        latents,
        voxel_resolution: Union[int, Tuple[int, int, int]] = 512,
        mc_threshold: float = 0.2,
        return_feat: bool = False,
        factor: float = 1.0,
    ):
        if isinstance(voxel_resolution, int):
            voxel_resolution = (voxel_resolution, voxel_resolution, voxel_resolution)
        elif isinstance(voxel_resolution, tuple):
            voxel_resolution = tuple(int(v / factor) for v in voxel_resolution)

        reconst_x = self.decoder(latents, factor=factor, return_feat=return_feat)
        if return_feat:
            return reconst_x
        return self.sparse2mesh(reconst_x, voxel_resolution=voxel_resolution, mc_threshold=mc_threshold)

    def sparse2mesh(
        self,
        reconst_x: torch.FloatTensor,
        voxel_resolution: Tuple[int, int, int] = (512, 512, 512),
        mc_threshold: float = 0.0,
    ):
        sparse_occ, sparse_index = reconst_x.feats.float(), reconst_x.coords
        batch_size = int(sparse_index[..., 0].max().cpu().numpy() + 1)

        meshes = []
        for i in range(batch_size):
            idx = sparse_index[..., 0] == i
            sparse_occ_i = sparse_occ[idx].squeeze(-1).cpu()
            sparse_index_i = sparse_index[idx][..., 1:].detach().cpu()
            voxel_resolution = tuple(int(v) for v in voxel_resolution)
            occ = torch.zeros(voxel_resolution)
            max_xyz = torch.tensor(voxel_resolution, dtype=sparse_index_i.dtype) - 1
            sparse_index_i = sparse_index_i.clamp(min=0)
            sparse_index_i[:, 0] = sparse_index_i[:, 0].clamp(max=max_xyz[0])
            sparse_index_i[:, 1] = sparse_index_i[:, 1].clamp(max=max_xyz[1])
            sparse_index_i[:, 2] = sparse_index_i[:, 2].clamp(max=max_xyz[2])
            occ[sparse_index_i[..., 0], sparse_index_i[..., 1], sparse_index_i[..., 2]] = sparse_occ_i

            vertices, faces, _, _ = measure.marching_cubes(
                occ.numpy(),
                mc_threshold,
                method="lewiner",
            )
            vertices = vertices / np.array(voxel_resolution) * 2 - 1
            meshes.append(trimesh.Trimesh(vertices, faces))

        return meshes
