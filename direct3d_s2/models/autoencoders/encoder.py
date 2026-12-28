from typing import *
import torch
import torch.nn as nn
import torch.nn.functional as F
from ...modules import sparse as sp
from .base import SparseTransformerBase


def _stage_channels(model_channels: int, downsample_levels: int) -> List[int]:
    """
    Build channel schedule used by sparse/dense baselines.
    Backward-compatible default (levels=3, model_channels=512): [32, 64, 128, 512].
    """
    if downsample_levels < 1:
        raise ValueError(f"downsample_levels must be >= 1, got {downsample_levels}")

    # Keep the first stage GroupNorm-safe when adding extra levels.
    first = 16 #max(32, model_channels // (2 ** (downsample_levels + 1)))
    channels = [first]
    for _ in range(downsample_levels):
        channels.append(channels[-1] * 2)
    # Keep model_channels as the transformer width (matches existing design).
    channels[-1] = model_channels
    print(f"Stage channels: {channels}")
    return channels


class SparseDownBlock3d(nn.Module):

    def __init__(
        self,
        channels: int,
        out_channels: Optional[int] = None,
        num_groups: int = 16, #32,
        use_checkpoint: bool = False,
    ):
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels

        self.act_layers = nn.Sequential(
            sp.SparseGroupNorm16(num_groups, channels),
            sp.SparseSiLU()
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

    def forward(self, x: torch.Tensor):
        if self.use_checkpoint:
            return torch.utils.checkpoint.checkpoint(self._forward, x, use_reentrant=False)
        else:
            return self._forward(x)


class SparseSDFEncoder(SparseTransformerBase):
    def __init__(
        self,
        resolution: int,
        in_channels: int,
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
        downsample_levels: int = 3,
    ):
        super().__init__(
            in_channels=in_channels,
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

        self.downsample_levels = int(downsample_levels)
        stage_channels = _stage_channels(model_channels, self.downsample_levels)
        self.stage_channels = stage_channels

        # Backward-compatible when downsample_levels=3.
        self.input_layer1 = sp.SparseLinear(1, stage_channels[0])
        self.downsample = nn.ModuleList([
            SparseDownBlock3d(
                channels=stage_channels[i],
                out_channels=stage_channels[i + 1],
                use_checkpoint=use_checkpoint,
            )
            for i in range(len(stage_channels) - 1)
        ])

        self.resolution = resolution
        self.out_layer = sp.SparseLinear(model_channels, 2 * latent_channels)

        self.initialize_weights()
        if use_fp16:
            self.convert_to_fp16()

    def initialize_weights(self) -> None:
        super().initialize_weights()
        # Zero-out output layers:
        nn.init.constant_(self.out_layer.weight, 0)
        nn.init.constant_(self.out_layer.bias, 0)

    def normalized_features(self, x: sp.SparseTensor, factor: float = None):
        """The tokens after the last transformer block and the parameter-free layer norm, i.e. the input of out_layer."""
        x = self.input_layer1(x)
        for block in self.downsample:
            x = block(x)
        h = super().forward(x, factor)
        h = h.type(x.dtype)
        return h.replace(F.layer_norm(h.feats, h.feats.shape[-1:]))

    def forward(self, x: sp.SparseTensor, factor: float = None):
        return self.out_layer(self.normalized_features(x, factor))
