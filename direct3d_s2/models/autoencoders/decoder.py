from typing import *
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from ...modules.utils import zero_module, convert_module_to_f16, convert_module_to_f32
from ...modules import sparse as sp
from .base import SparseTransformerBase
from .encoder import _stage_channels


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
            sp.SparseSiLU()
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
    
    def forward(self, x: torch.Tensor):
        if self.use_checkpoint:
            return torch.utils.checkpoint.checkpoint(self._forward, x, use_reentrant=False)
        else:
            return self._forward(x)


class SparseSDFDecoder(SparseTransformerBase):
    def __init__(
        self,
        resolution: int,
        model_channels: int,
        latent_channels: int,
        num_blocks: int,
        num_heads: Optional[int] = None,
        num_head_channels: Optional[int] = 64,
        mlp_ratio: float = 4,
        attn_mode: Literal["full", "shift_window", "shift_sequence", "shift_order", "swin"] = "swin",
        window_size: int = 8,
        pe_mode: Literal["ape", "rope"] = "ape",
        use_fp16: bool = False,
        use_checkpoint: bool = False,
        qk_rms_norm: bool = False,
        representation_config: dict = None,
        out_channels: int = 1,
        chunk_size: int = 1,
        downsample_levels: int = 3,
    ):
        super().__init__(
            in_channels=latent_channels,
            model_channels=model_channels,
            num_blocks=num_blocks,
            num_heads=num_heads,
            num_head_channels=num_head_channels,
            mlp_ratio=mlp_ratio,
            attn_mode=attn_mode,
            window_size=window_size,
            pe_mode=pe_mode,
            use_fp16=use_fp16,
            use_checkpoint=use_checkpoint,
            qk_rms_norm=qk_rms_norm,
        )
        self.resolution = resolution
        self.rep_config = representation_config
        self.out_channels = out_channels
        self.chunk_size = chunk_size
        self.downsample_levels = int(downsample_levels)
        stage_channels = _stage_channels(model_channels, self.downsample_levels)
        decoder_channels = list(reversed(stage_channels))
        self.final_channels = decoder_channels[-1]

        # Backward-compatible when downsample_levels=3.
        self.upsample = nn.ModuleList([
            SparseSubdivideBlock3d(
                channels=decoder_channels[i],
                out_channels=decoder_channels[i + 1],
                use_checkpoint=use_checkpoint,
            )
            for i in range(len(decoder_channels) - 1)
        ])

        self.out_layer = sp.SparseLinear(self.final_channels, self.out_channels)
        self.out_active = sp.SparseTanh()

        self.initialize_weights()
        if use_fp16:
            self.convert_to_fp16()

    def initialize_weights(self) -> None:
        super().initialize_weights()
        # Zero-out output layers:
        nn.init.constant_(self.out_layer.weight, 0)
        nn.init.constant_(self.out_layer.bias, 0)

    def convert_to_fp16(self) -> None:
        """
        Convert the torso of the model to float16.
        """
        super().convert_to_fp16()
        self.upsample.apply(convert_module_to_f16)

    def convert_to_fp32(self) -> None:
        """
        Convert the torso of the model to float32.
        """
        super().convert_to_fp32()
        self.upsample.apply(convert_module_to_f32)  
    
    @torch.no_grad()
    def split_for_meshing(self, x: sp.SparseTensor, chunk_size=4, padding=4):
        
        sub_resolution = self.resolution // chunk_size
        upsample_ratio = 2 ** len(self.upsample)
        assert sub_resolution % padding == 0
        out = []
        
        for i in range(chunk_size):
            for j in range(chunk_size):
                for k in range(chunk_size):
                    # Calculate padded boundaries
                    start_x = max(0, i * sub_resolution - padding)
                    end_x = min((i + 1) * sub_resolution + padding, self.resolution)
                    start_y = max(0, j * sub_resolution - padding)
                    end_y = min((j + 1) * sub_resolution + padding, self.resolution)
                    start_z = max(0, k * sub_resolution - padding)
                    end_z = min((k + 1) * sub_resolution + padding, self.resolution)
                    
                    # Store original (unpadded) boundaries for later cropping
                    orig_start_x = i * sub_resolution
                    orig_end_x = (i + 1) * sub_resolution
                    orig_start_y = j * sub_resolution
                    orig_end_y = (j + 1) * sub_resolution
                    orig_start_z = k * sub_resolution
                    orig_end_z = (k + 1) * sub_resolution

                    mask = torch.logical_and(
                        torch.logical_and(
                            torch.logical_and(x.coords[:, 1] >= start_x, x.coords[:, 1] < end_x),
                            torch.logical_and(x.coords[:, 2] >= start_y, x.coords[:, 2] < end_y)
                        ),
                        torch.logical_and(x.coords[:, 3] >= start_z, x.coords[:, 3] < end_z)
                    )

                    if mask.sum() > 0:
                        # Get the coordinates and shift them to local space
                        coords = x.coords[mask].clone()
                        # Shift to local coordinates
                        coords[:, 1:] = coords[:, 1:] - torch.tensor([start_x, start_y, start_z], 
                                                                    device=coords.device).view(1, 3)

                        chunk_tensor = sp.SparseTensor(x.feats[mask], coords)
                        # Store the boundaries and offsets as metadata for later reconstruction.
                        # 'original' is the exclusive [start, end) fine-grid range covered by this
                        # tile: coarse index p subdivides into fine indices [p*r, (p+1)*r), so the
                        # tile's fine-grid end is exactly orig_end*upsample_ratio (NOT
                        # orig_end*upsample_ratio + (upsample_ratio - 1), which would reach one
                        # full upsample_ratio block into the next tile and, since chunks are
                        # concatenated without deduplication, silently duplicate that shared
                        # boundary strip in the output).
                        chunk_tensor.bounds = {
                            'original': (orig_start_x * upsample_ratio, orig_end_x * upsample_ratio, orig_start_y * upsample_ratio, orig_end_y * upsample_ratio, orig_start_z * upsample_ratio, orig_end_z * upsample_ratio),
                            'offsets': (start_x * upsample_ratio, start_y * upsample_ratio, start_z * upsample_ratio)  # Store offsets for reconstruction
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

        # Store the boundaries and offsets as metadata for later reconstruction.
        # See split_for_meshing's 'original' comment: the fine-grid end is exactly
        # orig_end * upsample_ratio (exclusive), not + (upsample_ratio - 1).
        bounds = {
            'original': (orig_start_x * upsample_ratio, orig_end_x * upsample_ratio, orig_start_y * upsample_ratio, orig_end_y * upsample_ratio, orig_start_z * upsample_ratio, orig_end_z * upsample_ratio),
            'start': (start_x, end_x, start_y, end_y, start_z, end_z),
            'offsets': (start_x * upsample_ratio, start_y * upsample_ratio, start_z * upsample_ratio)  # Store offsets for reconstruction
        }
        return bounds
    
    def forward_single_chunk(self, x: sp.SparseTensor, padding=4):
        
        bounds = self.split_single_chunk(x, self.chunk_size, padding=padding)

        start_x, end_x, start_y, end_y, start_z, end_z = bounds['start']
        mask = torch.logical_and(
            torch.logical_and(
                torch.logical_and(x.coords[:, 1] >= start_x, x.coords[:, 1] < end_x),
                torch.logical_and(x.coords[:, 2] >= start_y, x.coords[:, 2] < end_y)
            ),
            torch.logical_and(x.coords[:, 3] >= start_z, x.coords[:, 3] < end_z)
        )

        # Shift to local coordinates
        coords = x.coords.clone()
        coords[:, 1:] = coords[:, 1:] - torch.tensor([start_x, start_y, start_z], 
                                                    device=coords.device).view(1, 3)

        chunk = sp.SparseTensor(x.feats[mask], coords[mask])
    
        chunk_result = self.upsamples(chunk)

        coords = chunk_result.coords.clone()

        # Restore global coordinates
        offsets = torch.tensor(bounds['offsets'], 
                                device=coords.device).view(1, 3)
        coords[:, 1:] = coords[:, 1:] + offsets

        # Filter points within original bounds
        original = bounds['original']
        within_bounds = torch.logical_and(
            torch.logical_and(
                torch.logical_and(
                    coords[:, 1] >= original[0],
                    coords[:, 1] < original[1]
                ),
                torch.logical_and(
                    coords[:, 2] >= original[2],
                    coords[:, 2] < original[3]
                )
            ),
            torch.logical_and(
                coords[:, 3] >= original[4],
                coords[:, 3] < original[5]
            )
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
        else:
            return output
    
    def forward(self, x: sp.SparseTensor, factor: float = None, return_feat: bool = False):
        h = super().forward(x, factor)
        if self.chunk_size <= 1:
            for block in self.upsample:
                h = block(h)
            h = h.type(x.dtype)

            if return_feat:
                return self.out_active(self.out_layer(h)), h
        
            h = self.out_layer(h)
            h = self.out_active(h)
            return h
        else:
            if self.training:
                return self.forward_single_chunk(h)
            else:
                batch_size = x.shape[0]                
                chunks = self.split_for_meshing(h, chunk_size=self.chunk_size)
                all_coords, all_feats = [], []
                for chunk_idx, chunk in enumerate(chunks):
                    chunk_result = self.upsamples(chunk)

                    for b in range(batch_size):
                        mask = torch.nonzero(chunk_result.coords[:, 0] == b).squeeze(-1)
                        if mask.numel() > 0:
                            coords = chunk_result.coords[mask].clone()

                            # Restore global coordinates
                            offsets = torch.tensor(chunk.bounds['offsets'], 
                                                    device=coords.device).view(1, 3)
                            coords[:, 1:] = coords[:, 1:] + offsets

                            # Filter points within original bounds
                            bounds = chunk.bounds['original']
                            within_bounds = torch.logical_and(
                                torch.logical_and(
                                    torch.logical_and(
                                        coords[:, 1] >= bounds[0],
                                        coords[:, 1] < bounds[1]
                                    ),
                                    torch.logical_and(
                                        coords[:, 2] >= bounds[2],
                                        coords[:, 2] < bounds[3]
                                    )
                                ),
                                torch.logical_and(
                                    coords[:, 3] >= bounds[4],
                                    coords[:, 3] < bounds[5]
                                )
                            )
                            
                            if within_bounds.any():
                                all_coords.append(coords[within_bounds])
                                all_feats.append(chunk_result.feats[mask][within_bounds])
                    
                    if not self.training:
                        torch.cuda.empty_cache()

                final_coords = torch.cat(all_coords)
                final_feats = torch.cat(all_feats)
                
                return sp.SparseTensor(final_feats, final_coords)
            

# Our class definition for occupancy decoder
class SparseOccupancyDecoder(SparseSDFDecoder):
    def __init__(self,
        resolution: int,
        model_channels: int,
        latent_channels: int,
        num_blocks: int,
        num_heads: Optional[int] = None,
        num_head_channels: Optional[int] = 64,
        mlp_ratio: float = 4,
        attn_mode: Literal["full", "shift_window", "shift_sequence", "shift_order", "swin"] = "swin",
        window_size: int = 8,
        pe_mode: Literal["ape", "rope"] = "ape",
        use_fp16: bool = False,
        use_checkpoint: bool = False,
        qk_rms_norm: bool = False,
        representation_config: dict = None,
        out_channels: int = 1,
        chunk_size: int = 1,
        downsample_levels: int = 3,):
        super().__init__(
            resolution=resolution,
            model_channels=model_channels,
            latent_channels=latent_channels,
            num_blocks=num_blocks,
            num_heads=num_heads,
            num_head_channels=num_head_channels,
            mlp_ratio=mlp_ratio,
            attn_mode=attn_mode,
            window_size=window_size,
            pe_mode=pe_mode,
            use_fp16=use_fp16,
            use_checkpoint=use_checkpoint,
            qk_rms_norm=qk_rms_norm,
            representation_config=representation_config,
            out_channels=out_channels,
            chunk_size=chunk_size,
            downsample_levels=downsample_levels,
        )
        # We shall update the decoder head to use logits for occupancy prediction
        self.out_layer = sp.SparseLinear(self.final_channels, self.out_channels)
        self.out_active = sp.SparseActivation(nn.Identity())


class SparseHierarchicalOccupancyDecoder(SparseOccupancyDecoder):
    def __init__(self,
        resolution: int,
        model_channels: int,
        latent_channels: int,
        num_blocks: int,
        num_heads: Optional[int] = None,
        num_head_channels: Optional[int] = 64,
        mlp_ratio: float = 4,
        attn_mode: Literal["full", "shift_window", "shift_sequence", "shift_order", "swin"] = "swin",
        window_size: int = 8,
        pe_mode: Literal["ape", "rope"] = "ape",
        use_fp16: bool = False,
        use_checkpoint: bool = False,
        qk_rms_norm: bool = False,
        representation_config: dict = None,
        out_channels: int = 1,
        chunk_size: int = 1,
        downsample_levels: int = 3,
        hierarchical_levels: Optional[int] = None,
        hierarchical_mlp_hidden: int = 16,):
        super().__init__(
            resolution=resolution,
            model_channels=model_channels,
            latent_channels=latent_channels,
            num_blocks=num_blocks,
            num_heads=num_heads,
            num_head_channels=num_head_channels,
            mlp_ratio=mlp_ratio,
            attn_mode=attn_mode,
            window_size=window_size,
            pe_mode=pe_mode,
            use_fp16=use_fp16,
            use_checkpoint=use_checkpoint,
            qk_rms_norm=qk_rms_norm,
            representation_config=representation_config,
            out_channels=out_channels,
            chunk_size=chunk_size,
            downsample_levels=downsample_levels,
        )

        stage_channels = _stage_channels(model_channels, self.downsample_levels)
        decoder_channels = list(reversed(stage_channels))
        self._decoder_level_channels = list(reversed(decoder_channels))  # level0 -> finest

        self.hierarchical_levels = (
            len(self._decoder_level_channels)
            if hierarchical_levels is None
            else int(hierarchical_levels)
        )
        if self.hierarchical_levels != len(self._decoder_level_channels):
            raise ValueError(
                "hierarchical_levels must match decoder levels "
                f"({len(self._decoder_level_channels)}), got {self.hierarchical_levels}"
            )

        self.hierarchical_heads = nn.ModuleDict(
            {
                f"level_{level}": nn.Sequential(
                    sp.SparseLinear(self._decoder_level_channels[level], hierarchical_mlp_hidden),
                    sp.SparseSiLU(),
                    sp.SparseLinear(hierarchical_mlp_hidden, out_channels),
                    sp.SparseActivation(nn.Identity()),
                )
                for level in range(self.hierarchical_levels)
            }
        )

    def _build_hierarchical_logits(self, decoder_stages: List[sp.SparseTensor]) -> Dict[str, sp.SparseTensor]:
        """
        decoder_stages is ordered coarse->fine.
        hierarchy levels are emitted as level_0 (finest) ... level_N (coarsest).
        """
        out = {}
        for level in range(self.hierarchical_levels):
            stage_tensor = decoder_stages[-(level + 1)]
            out[f"reconst_x_level_{level}"] = self.hierarchical_heads[f"level_{level}"](stage_tensor)
        return out

    def _decode_chunk_stages(self, chunk: sp.SparseTensor) -> List[sp.SparseTensor]:
        """
        Decode one local chunk and return intermediate decoder stages (coarse->fine).
        """
        stages = [chunk]
        h = chunk
        for block in self.upsample:
            h = block(h)
            stages.append(h)
        return stages

    def _recover_coarse_bounds(
        self,
        final_original_bounds: Tuple[int, int, int, int, int, int],
        final_offsets: Tuple[int, int, int],
    ) -> Tuple[Tuple[int, int, int], Tuple[int, int, int], Tuple[int, int, int]]:
        """
        Recover coarse-grid bounds from final-grid metadata.

        Existing chunk code stores `original` and `offsets` at the highest resolution.
        For hierarchical supervision we need the same region at every stage, so we first
        recover coarse (pre-upsample) start/end and padded start, then rescale per stage.
        """
        total_ratio = 2 ** len(self.upsample)

        coarse_original_start = (
            int(final_original_bounds[0] // total_ratio),
            int(final_original_bounds[2] // total_ratio),
            int(final_original_bounds[4] // total_ratio),
        )
        coarse_original_end = (
            int(final_original_bounds[1] // total_ratio),
            int(final_original_bounds[3] // total_ratio),
            int(final_original_bounds[5] // total_ratio),
        )
        coarse_padded_start = (
            int(final_offsets[0] // total_ratio),
            int(final_offsets[1] // total_ratio),
            int(final_offsets[2] // total_ratio),
        )
        return coarse_original_start, coarse_original_end, coarse_padded_start

    def _stage_offsets_and_bounds(
        self,
        coarse_original_start: Tuple[int, int, int],
        coarse_original_end: Tuple[int, int, int],
        coarse_padded_start: Tuple[int, int, int],
        stage_index: int,
    ) -> Tuple[Tuple[int, int, int], Tuple[int, int, int, int, int, int]]:
        """
        Build per-stage global offsets and crop bounds.

        stage_index=0 is coarse decoder input, stage_index=len(self.upsample) is finest.
        """
        stage_ratio = 2 ** stage_index
        stage_offsets = (
            int(coarse_padded_start[0] * stage_ratio),
            int(coarse_padded_start[1] * stage_ratio),
            int(coarse_padded_start[2] * stage_ratio),
        )
        stage_original_bounds = (
            int(coarse_original_start[0] * stage_ratio),
            int(coarse_original_end[0] * stage_ratio),
            int(coarse_original_start[1] * stage_ratio),
            int(coarse_original_end[1] * stage_ratio),
            int(coarse_original_start[2] * stage_ratio),
            int(coarse_original_end[2] * stage_ratio),
        )
        return stage_offsets, stage_original_bounds

    def _to_global_and_crop(
        self,
        stage_tensor: sp.SparseTensor,
        stage_offsets: Tuple[int, int, int],
        stage_original_bounds: Tuple[int, int, int, int, int, int],
        return_none_if_empty: bool = False,
    ) -> Optional[sp.SparseTensor]:
        """
        Convert one stage from chunk-local coordinates to global coordinates and crop.

        Why this is needed:
        - Chunk decoding is computed in local chunk coordinates.
        - Loss supervision is built in global volume coordinates.
        - We therefore add the stage-specific global offset, then crop to the
          non-overlapping "original" chunk window at this stage.
        """
        coords = stage_tensor.coords.clone()
        coords[:, 1:] = coords[:, 1:] + torch.tensor(
            stage_offsets, device=coords.device
        ).view(1, 3)

        bounds = stage_original_bounds
        within_bounds = torch.logical_and(
            torch.logical_and(
                torch.logical_and(coords[:, 1] >= bounds[0], coords[:, 1] < bounds[1]),
                torch.logical_and(coords[:, 2] >= bounds[2], coords[:, 2] < bounds[3]),
            ),
            torch.logical_and(coords[:, 3] >= bounds[4], coords[:, 3] < bounds[5]),
        )
        if return_none_if_empty and (not within_bounds.any()):
            return None
        return sp.SparseTensor(stage_tensor.feats[within_bounds], coords[within_bounds])

    def forward(
        self,
        x: sp.SparseTensor,
        factor: float = None,
        return_feat: bool = False,
        return_hierarchical: bool = False,
    ):
        if not return_hierarchical:
            return super().forward(x, factor=factor, return_feat=return_feat)
        h = SparseTransformerBase.forward(self, x, factor)

        if self.chunk_size <= 1:
            decoder_stages = [h]
            for block in self.upsample:
                h = block(h)
                decoder_stages.append(h)
            h = h.type(x.dtype)

            reconst_x = self.out_active(self.out_layer(h))
            hierarchical_logits = self._build_hierarchical_logits(decoder_stages)
            if return_feat:
                return reconst_x, h, hierarchical_logits
            return reconst_x, hierarchical_logits

        # Chunked hierarchical path.
        if self.training:
            bounds = self.split_single_chunk(h, self.chunk_size, padding=4)
            start_x, end_x, start_y, end_y, start_z, end_z = bounds["start"]

            mask = torch.logical_and(
                torch.logical_and(
                    torch.logical_and(h.coords[:, 1] >= start_x, h.coords[:, 1] < end_x),
                    torch.logical_and(h.coords[:, 2] >= start_y, h.coords[:, 2] < end_y),
                ),
                torch.logical_and(h.coords[:, 3] >= start_z, h.coords[:, 3] < end_z),
            )

            # Decode in chunk-local coordinates: subtract padded chunk start.
            local_coords = h.coords.clone()
            local_coords[:, 1:] = local_coords[:, 1:] - torch.tensor(
                [start_x, start_y, start_z], device=local_coords.device
            ).view(1, 3)
            chunk = sp.SparseTensor(h.feats[mask], local_coords[mask])

            local_stages = self._decode_chunk_stages(chunk)
            coarse_original_start, coarse_original_end, coarse_padded_start = self._recover_coarse_bounds(
                bounds["original"], bounds["offsets"]
            )

            decoder_stages = []
            for stage_index, stage_tensor in enumerate(local_stages):
                stage_offsets, stage_original_bounds = self._stage_offsets_and_bounds(
                    coarse_original_start=coarse_original_start,
                    coarse_original_end=coarse_original_end,
                    coarse_padded_start=coarse_padded_start,
                    stage_index=stage_index,
                )
                global_stage = self._to_global_and_crop(
                    stage_tensor=stage_tensor,
                    stage_offsets=stage_offsets,
                    stage_original_bounds=stage_original_bounds,
                    return_none_if_empty=False,
                )
                decoder_stages.append(global_stage)
        else:
            chunks = self.split_for_meshing(h, chunk_size=self.chunk_size)
            num_stages = len(self.upsample) + 1
            stage_coords: List[List[torch.Tensor]] = [[] for _ in range(num_stages)]
            stage_feats: List[List[torch.Tensor]] = [[] for _ in range(num_stages)]

            for chunk in chunks:
                local_stages = self._decode_chunk_stages(chunk)
                coarse_original_start, coarse_original_end, coarse_padded_start = self._recover_coarse_bounds(
                    chunk.bounds["original"], chunk.bounds["offsets"]
                )

                for stage_index, stage_tensor in enumerate(local_stages):
                    stage_offsets, stage_original_bounds = self._stage_offsets_and_bounds(
                        coarse_original_start=coarse_original_start,
                        coarse_original_end=coarse_original_end,
                        coarse_padded_start=coarse_padded_start,
                        stage_index=stage_index,
                    )
                    global_stage = self._to_global_and_crop(
                        stage_tensor=stage_tensor,
                        stage_offsets=stage_offsets,
                        stage_original_bounds=stage_original_bounds,
                        return_none_if_empty=True,
                    )
                    if global_stage is not None:
                        stage_coords[stage_index].append(global_stage.coords)
                        stage_feats[stage_index].append(global_stage.feats)

                torch.cuda.empty_cache()

            decoder_stages = []
            for stage_index in range(num_stages):
                decoder_stages.append(
                    sp.SparseTensor(
                        torch.cat(stage_feats[stage_index], dim=0),
                        torch.cat(stage_coords[stage_index], dim=0),
                    )
                )

        finest_stage = decoder_stages[-1].type(x.dtype)
        reconst_x = self.out_active(self.out_layer(finest_stage))
        hierarchical_logits = self._build_hierarchical_logits(decoder_stages)
        if return_feat:
            return reconst_x, finest_stage, hierarchical_logits
        return reconst_x, hierarchical_logits
