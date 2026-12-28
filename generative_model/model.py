"""Flow velocity models for bottleneck occupancy and sparse latent features.

Both models accept continuous t in [0, 1]: t=0 is noise, t=1 is data.
Flow matching uses x_t = (1 - t) * noise + t * data and velocity data - noise.
Sampling integrates this velocity from t=0 to t=1. The timestep embedding
uses TRELLIS's t * 1000 scaling; callers must not rescale time again.

Reference implementations:
https://github.com/microsoft/TRELLIS/blob/main/trellis/trainers/flow_matching/flow_matching.py
https://github.com/microsoft/TRELLIS/blob/main/trellis/models/structured_latent_flow.py
https://github.com/microsoft/TRELLIS/blob/main/configs/generation/slat_flow_txt_dit_B_64l8p2_fp16.json

Adaptations: MONAI U-Net for dense occupancy; Direct3D-S2 sparse convolutions
and PyTorch SDPA for features; no text/image cross-attention. These adaptations
require training evaluation and do not inherit TRELLIS's published results.

Both denoisers are regularized as in EDM (Karras et al., 2022): dropout inside
each residual block, right before its second convolution, and nowhere else.
https://github.com/NVlabs/edm/blob/main/training/networks.py
"""

import torch
from torch import nn
from torch.nn import functional as F
from monai.apps.generation.maisi.networks.diffusion_model_unet_maisi import DiffusionModelUNetMaisi
from monai.networks.nets.diffusion_model_unet import DiffusionUNetResnetBlock, get_timestep_embedding

import direct3d_s2.modules.sparse as sp
from direct3d_s2.modules.norm import LayerNorm32


def add_resblock_dropout(unet: nn.Module, p: float) -> None:
    """Apply dropout before conv2 of every MONAI DiffusionUNetResnetBlock in unet.

    MONAI's residual blocks have no dropout option. A forward pre-hook on conv2
    adds it without changing state_dict keys, so existing checkpoints still load.
    Dropout follows the module's train/eval mode.
    """
    def dropout_hook(conv: nn.Module, args: tuple) -> tuple:
        return (F.dropout(args[0], p, training=conv.training),)

    for module in unet.modules():
        if isinstance(module, DiffusionUNetResnetBlock):
            module.conv2.register_forward_pre_hook(dropout_hook)


class OccupancyFlowModel(nn.Module):
    """Dense U-Net mapping noisy occupancy (B, 1, X, Y, Z) to velocity.

    Spatial dimensions must be divisible by 2 ** (len(channels) - 1).
    Full self-attention at the coarsest resolution provides global context;
    convolutional skip connections preserve detail at finer resolutions.
    The output is an unconstrained velocity, not an occupancy probability.
    Set use_flash_attention=False for CPU runs; MONAI requires CUDA to enable
    its U-Net SDPA option, even though the attention operation supports CPU.
    dropout is the EDM-style residual-block dropout rate.
    """

    def __init__(
        self,
        channels: tuple[int, ...] = (32, 64, 128, 256),
        num_res_blocks: int = 2,
        norm_num_groups: int = 32,
        num_head_channels: int = 64,
        use_flash_attention: bool = True,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.net = DiffusionModelUNetMaisi(
            spatial_dims=3,
            in_channels=1,
            out_channels=1,
            num_channels=channels,
            num_res_blocks=num_res_blocks,
            attention_levels=(False,) * (len(channels) - 1) + (True,),
            norm_num_groups=norm_num_groups,
            num_head_channels=num_head_channels,
            with_conditioning=False,
            use_flash_attention=use_flash_attention,
        )
        add_resblock_dropout(self.net, dropout)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.net(x=x, timesteps=t * 1000)


class SparseResidualBlock(nn.Module):
    """Two spatial convolutions with per-sample time modulation and dropout before the second."""

    def __init__(self, channels: int, time_channels: int, out_channels: int, dropout: float):
        super().__init__()
        self.dropout = dropout
        self.norm1 = LayerNorm32(channels, eps=1e-6)
        self.norm2 = LayerNorm32(out_channels, elementwise_affine=False, eps=1e-6)
        # Leaving padding unspecified preserves the active set on both backends.
        self.conv1 = sp.SparseConv3d(channels, out_channels, kernel_size=3)
        self.conv2 = sp.SparseConv3d(out_channels, out_channels, kernel_size=3)
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(time_channels, 2 * out_channels))
        self.skip = nn.Identity() if channels == out_channels else sp.SparseLinear(channels, out_channels)
        for parameter in self.conv2.parameters():
            nn.init.zeros_(parameter)

    def forward(self, x: sp.SparseTensor, time_embedding: torch.Tensor) -> sp.SparseTensor:
        h = self.conv1(x.replace(F.silu(self.norm1(x.feats))))
        scale, shift = self.time_projection(time_embedding)[h.coords[:, 0].long()].chunk(2, dim=1)
        features = self.norm2(h.feats) * (1 + scale) + shift
        features = F.dropout(F.silu(features), self.dropout, training=self.training)
        h = self.conv2(h.replace(features))
        return h.replace(self.skip(x).feats + h.feats)


class GlobalTransformerBlock(nn.Module):
    """Full self-attention and an MLP, both gated by timestep conditioning.

    Input is (B, tokens, channels). Zero-initialized modulation makes each
    block start as an identity, following the adaptive LayerNorm DiT design.
    """

    def __init__(self, channels: int, num_heads: int):
        super().__init__()
        self.norm1 = LayerNorm32(channels, elementwise_affine=False, eps=1e-6)
        self.norm2 = LayerNorm32(channels, elementwise_affine=False, eps=1e-6)
        self.num_heads = num_heads
        self.qkv = nn.Linear(channels, 3 * channels)
        self.attention_output = nn.Linear(channels, channels)
        self.q_gain = nn.Parameter(torch.ones(num_heads, 1, channels // num_heads))
        self.k_gain = nn.Parameter(torch.ones(num_heads, 1, channels // num_heads))
        self.mlp = nn.Sequential(
            nn.Linear(channels, 4 * channels),
            nn.GELU(approximate="tanh"),
            nn.Linear(4 * channels, channels),
        )
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(channels, 6 * channels))
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def _attention(self, x: torch.Tensor) -> torch.Tensor:
        batch, tokens, channels = x.shape
        qkv = self.qkv(x).reshape(batch, tokens, 3, self.num_heads, channels // self.num_heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(dim=0)
        # TRELLIS normalizes Q/K in float32, with a learned gain per head/channel.
        scale = q.shape[-1] ** 0.5
        q = (F.normalize(q.float(), dim=-1) * self.q_gain * scale).to(v.dtype)
        k = (F.normalize(k.float(), dim=-1) * self.k_gain * scale).to(v.dtype)
        h = F.scaled_dot_product_attention(q, k, v)
        return self.attention_output(h.transpose(1, 2).reshape(batch, tokens, channels))

    def forward(self, x: torch.Tensor, time_embedding: torch.Tensor) -> torch.Tensor:
        shift_attn, scale_attn, gate_attn, shift_mlp, scale_mlp, gate_mlp = (
            self.modulation(time_embedding).unsqueeze(1).chunk(6, dim=-1)
        )
        h = self.norm1(x) * (1 + scale_attn) + shift_attn
        x = x + gate_attn * self._attention(h)
        h = self.norm2(x) * (1 + scale_mlp) + shift_mlp
        return x + gate_mlp * self.mlp(h)


def _pool_tokens(x: sp.SparseTensor, patch_size: int) -> tuple:
    """Average occupied voxels per patch and retain the exact inverse mapping."""
    patch_coords = x.coords.clone()
    patch_coords[:, 1:] //= patch_size
    patch_coords, inverse, counts = torch.unique(
        patch_coords, dim=0, sorted=True, return_inverse=True, return_counts=True
    )
    features = x.feats.new_zeros((len(patch_coords), x.feats.shape[1]))
    features.index_add_(0, inverse, x.feats)
    features = features / counts[:, None].to(features.dtype)
    return features, patch_coords, inverse


class FeatureFlowModel(nn.Module):
    """Predict sparse feature velocity using local detail and global context.

    Input and output are Direct3D-S2 SparseTensors with (N, latent_channels)
    features and fixed (batch, x, y, z) coordinates, grouped by sample.
    Local convolutions encode features before pooling into spatial patches.
    All occupied patches within a sample attend to each other, including
    disconnected regions. XYZ sinusoidal embeddings supply spatial position.
    An inverse patch mapping and a local skip restore the original row order.

    Attention runs separately per sample, without padding or cross-sample
    mixing. Its compute cost is quadratic in the number of occupied patches;
    patch_size controls this cost. The transformer uses 384 channels, 8 blocks,
    and 6 heads, with 128 local channels and two input/output residual blocks
    on each side. This is unconditional generation;
    TRELLIS's text/image cross-attention is omitted because there is no such input.
    dropout is the EDM-style rate inside the residual blocks only.
    """

    def __init__(
        self,
        latent_channels: int,
        channels: int = 384,
        num_blocks: int = 8,
        num_heads: int = 6,
        local_channels: int = 128,
        patch_size: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.latent_channels = latent_channels
        self.channels = channels
        self.patch_size = patch_size
        # TRELLIS uses a fixed 256-dimensional sinusoid followed by a C -> C MLP.
        self.time_mlp = nn.Sequential(
            nn.Linear(256, channels),
            nn.SiLU(),
            nn.Linear(channels, channels),
        )
        self.input_layer = sp.SparseLinear(latent_channels, local_channels)
        self.encoder = SparseResidualBlock(local_channels, channels, local_channels, dropout)
        self.patch_encoder = SparseResidualBlock(local_channels, channels, channels, dropout)
        frequencies = 10000 ** (-torch.arange(channels // 6, dtype=torch.float32) / (channels // 6))
        self.register_buffer("position_frequencies", frequencies, persistent=False)
        self.blocks = nn.ModuleList([GlobalTransformerBlock(channels, num_heads) for _ in range(num_blocks)])
        self.unpatch_decoder = SparseResidualBlock(2 * channels, channels, local_channels, dropout)
        self.decoder = SparseResidualBlock(2 * local_channels, channels, local_channels, dropout)
        self.output_layer = sp.SparseLinear(local_channels, latent_channels)
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        """TRELLIS linear, timestep, modulation, and velocity-head initialization."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        nn.init.normal_(self.time_mlp[0].weight, std=0.02)
        nn.init.normal_(self.time_mlp[2].weight, std=0.02)
        for block in self.blocks:
            nn.init.zeros_(block.modulation[-1].weight)
            nn.init.zeros_(block.modulation[-1].bias)
        nn.init.zeros_(self.output_layer.weight)
        nn.init.zeros_(self.output_layer.bias)

    def forward(self, x: sp.SparseTensor, t: torch.Tensor) -> sp.SparseTensor:
        time_embedding = self.time_mlp(get_timestep_embedding(t * 1000, 256))
        skip = self.encoder(self.input_layer(x), time_embedding)
        features, patch_coords, inverse = _pool_tokens(skip, self.patch_size)
        coarse = self.patch_encoder(sp.SparseTensor(features, patch_coords), time_embedding)
        angles = patch_coords[:, 1:, None].float() * self.position_frequencies
        positions = torch.cat((angles.sin(), angles.cos()), dim=-1).flatten(1)
        features = coarse.feats + F.pad(positions, (0, self.channels - positions.shape[1]))

        lengths = torch.bincount(patch_coords[:, 0].long(), minlength=len(t)).tolist()
        outputs = []
        for sample_index, sample_features in enumerate(features.split(lengths)):
            h = sample_features.unsqueeze(0)
            for block in self.blocks:
                h = block(h, time_embedding[sample_index : sample_index + 1])
            outputs.append(h.squeeze(0))

        features = torch.cat((torch.cat(outputs), coarse.feats), dim=1)[inverse]
        h = self.unpatch_decoder(skip.replace(features), time_embedding)
        features = torch.cat((h.feats, skip.feats), dim=1)
        h = self.decoder(skip.replace(features), time_embedding)
        h = h.replace(F.layer_norm(h.feats, h.feats.shape[-1:]))
        return self.output_layer(h)
