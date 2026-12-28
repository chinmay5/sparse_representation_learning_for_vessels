"""
Models of the representation-learning methods: the 3D conv head on frozen dense latents, the end-to-end MONAI baselines (3D ResNet /
ViT) on the dense volumes, and the graph / token networks (message passing on the Voreen graph or per-token layers on the
frozen SparseVAE tokens, then a PMA readout).
"""
import torch
import torch.nn.functional as F
from monai.networks.nets import ViT, resnet
from torch import nn
from torch_geometric.nn import GATv2Conv, GCNConv, GINConv, SAGEConv
from torch_geometric.nn.aggr import SetTransformerAggregation
from torch_geometric.utils import coalesce, scatter


DENSE_LATENT_CHANNELS = 2  # channels of the dense MAISI VAE latent


class DenseCNN(nn.Module):
    """Conv3d(C, 32) - BN - ReLU - Conv3d(32, 64) - BN - ReLU - global average pool - Dropout - Linear on the (X, Y, Z, C)-flattened latent."""

    def __init__(self, grid_size_xyz, in_channels: int, num_outputs: int, dropout: float):
        super().__init__()
        self.grid_size_xyz = tuple(int(size) for size in grid_size_xyz)
        self.in_channels = int(in_channels)
        self.features = nn.Sequential(
            nn.Conv3d(self.in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.Conv3d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
        )
        self.classifier = nn.Sequential(nn.Dropout(float(dropout)), nn.Linear(64, int(num_outputs)))

    def forward(self, x):
        batch_size = x.shape[0]
        grid = x.reshape(batch_size, *self.grid_size_xyz, self.in_channels)
        grid = grid.permute(0, 4, 1, 2, 3).contiguous()
        return self.classifier(self.features(grid))


RESNET_BUILDERS = {10: resnet.resnet10, 18: resnet.resnet18, 34: resnet.resnet34}


def build_resnet(depth: int, num_classes: int, stem_stride: int):
    """
    MONAI resnet<depth> for 1-channel 3D input: stock except for the stem conv stride (stem_stride; MONAI's default 1 gives
    a 64-channel full-resolution stem output of ~16 GiB at batch 1 for a 320^3 input), i.e. 7^3 conv1, max-pool, shortcut
    "B", stage widths 64, 128, 256, 512 as in MONAI's defaults.
    """
    if depth not in RESNET_BUILDERS:
        raise ValueError("RESNET_DEPTH must be one of [10, 18, 34].")
    return RESNET_BUILDERS[depth](
        spatial_dims=3, n_input_channels=1, num_classes=num_classes, conv1_t_stride=int(stem_stride)
    )


class EndPaddedViT(ViT):
    """
    MONAI ViT that zero-pads (background) its input at the end of each spatial axis up to img_size, so that a volume
    whose size is not a multiple of patch_size is tiled by the patches. Same parameters / state dict as ViT; inputs of
    size img_size pass unchanged.
    """

    def __init__(self, img_size, **kwargs):
        if kwargs.get("save_attn", False):
            raise ValueError("save_attn is not supported: EndPaddedViT always uses memory-efficient attention.")
        super().__init__(img_size=img_size, **kwargs)
        self.img_size = tuple(int(v) for v in img_size)
        # MONAI's ViT does not expose use_flash_attention, but every SABlock reads the attribute at forward time and
        # then calls F.scaled_dot_product_attention: numerically equivalent, with memory linear instead of quadratic in
        # the number of tokens (full-resolution INSTED at patch 16: 83k tokens, a ~55 GB attention matrix per layer).
        # SABlock passes dropout_p=dropout_rate to it even in eval mode, harmless as long as dropout_rate is 0.0 (the
        # value of every task's ViT); with dropout_rate > 0 the model would drop attention weights at inference too.
        for block in self.blocks:
            block.attn.use_flash_attention = True

    def forward(self, x):
        input_size = tuple(x.shape[2:])
        if any(size > target for size, target in zip(input_size, self.img_size)):
            raise ValueError(f"Input spatial size {input_size} exceeds the ViT img_size {self.img_size}.")
        padding = []  # F.pad order: (last axis start, last axis end, ..., first spatial axis start, end)
        for size, target in zip(reversed(input_size), reversed(self.img_size)):
            padding += [0, target - size]
        return super().forward(F.pad(x, padding))


def build_monai_model(
    *,
    model_type: str,
    num_classes: int,
    resnet_depth: int = 10,
    resnet_stem_stride: int = 1,
    vit_config=None,
):
    if model_type == "resnet":
        return build_resnet(depth=resnet_depth, num_classes=num_classes, stem_stride=resnet_stem_stride)

    if model_type == "vit":
        vit_defaults = {
            "in_channels": 1,
            "img_size": (160, 160, 208),
            "patch_size": (16, 16, 16),
            "hidden_size": 256,
            "mlp_dim": 512,
            "num_layers": 8,
            "num_heads": 8,
            "dropout_rate": 0.0,
            "spatial_dims": 3,
            "classification": True,
            "num_classes": num_classes,
            # Raw logits: MONAI's default "Tanh" would bound them to [-1, 1] under the CE / BCE losses.
            "post_activation": None,
        }
        if vit_config is not None:
            vit_defaults.update(vit_config)
        vit_defaults["num_classes"] = num_classes
        vit_defaults["classification"] = True
        return EndPaddedViT(**vit_defaults)

    raise ValueError(f"Unknown MONAI model_type: {model_type}. Expected one of ['resnet', 'vit'].")


def forward_logits(model, inputs: torch.Tensor) -> torch.Tensor:
    """Logits of a model that may return (logits, extras), as MONAI's ViT does."""
    output = model(inputs)
    if isinstance(output, tuple):
        return output[0]
    return output


class PMAHead(nn.Module):
    """
    Readout over the nodes / tokens of every graph: Set Transformer pooling by multihead attention (num_seed_points learned
    seed vectors attend over the features of width channels, no encoder / decoder blocks; the pooled seeds are
    concatenated), then Linear(seeds * channels, channels) - ReLU - Dropout - Linear(channels, num_outputs).
    """

    def __init__(self, channels, num_outputs, dropout, num_seed_points, heads):
        super().__init__()
        self.pma = SetTransformerAggregation(
            channels=channels,
            num_seed_points=num_seed_points,
            heads=heads,
            num_encoder_blocks=0,
            num_decoder_blocks=0,
            concat=True,
        )
        self.mlp = nn.Sequential(
            nn.Linear(num_seed_points * channels, channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(channels, num_outputs),
        )

    def forward(self, x, batch):
        if (batch[1:] < batch[:-1]).any():
            raise ValueError("SetTransformerAggregation needs the graph index of the nodes / tokens to be sorted.")
        return self.mlp(self.pma(x, batch))


BOTTLENECK_DIM = 2  # channels per node of the last graph layer: the latent channels per token of the SparseVAE


def build_conv(method, in_dim, out_dim, gatv2_heads):
    """One message-passing layer mapping in_dim -> out_dim features; the layers read no edge features."""
    if method == "gin":
        return GINConv(nn.Sequential(nn.Linear(in_dim, out_dim), nn.ReLU(), nn.Linear(out_dim, out_dim)))
    if method == "gcn":
        return GCNConv(in_dim, out_dim)
    if method == "sage":
        return SAGEConv(in_dim, out_dim)
    if method == "gatv2":
        return GATv2Conv(in_dim, out_dim // gatv2_heads, heads=gatv2_heads)
    raise ValueError(f"Unknown message-passing method {method}")


def build_output_conv(method, in_dim, out_dim, gatv2_heads):
    """The last message-passing layer in_dim -> out_dim (the bottleneck width); GIN keeps its MLP at width in_dim, GATv2 averages its heads."""
    if method == "gin":
        return GINConv(nn.Sequential(nn.Linear(in_dim, in_dim), nn.ReLU(), nn.Linear(in_dim, out_dim)))
    if method == "gcn":
        return GCNConv(in_dim, out_dim)
    if method == "sage":
        return SAGEConv(in_dim, out_dim)
    if method == "gatv2":
        return GATv2Conv(in_dim, out_dim, heads=gatv2_heads, concat=False)
    raise ValueError(f"Unknown message-passing method {method}")


def pool_to_cells(x, pos, graph_index, edge_index, cell_size):
    """
    Pools the nodes of a batch of graphs onto the voxel cells of cell_size voxels per axis, one cluster per (graph, cell).
    pos: voxel coordinates of the nodes. Returns the pooled features (mean over the nodes of a cluster), the graph index of the
    clusters (sorted, as the clusters are numbered by graph first) and the pooled edge_index (the edges between different
    clusters, one edge per ordered cluster pair).
    """
    cells = torch.floor(pos / cell_size).long()
    if (cells < 0).any():
        raise ValueError("Node positions must be non-negative voxel coordinates.")
    cells_per_axis = cells.max(dim=0).values + 1
    cell_id = (cells[:, 0] * cells_per_axis[1] + cells[:, 1]) * cells_per_axis[2] + cells[:, 2]
    key = graph_index * cells_per_axis.prod() + cell_id  # the graph index is the most significant part of the key
    _, cluster = torch.unique(key, return_inverse=True)
    num_clusters = int(cluster.max()) + 1
    pooled_x = scatter(x, cluster, dim=0, dim_size=num_clusters, reduce="mean")
    pooled_graph_index = scatter(graph_index, cluster, dim=0, dim_size=num_clusters, reduce="max")
    cluster_edges = cluster[edge_index]
    pooled_edge_index = coalesce(cluster_edges[:, cluster_edges[0] != cluster_edges[1]], num_nodes=num_clusters)
    return pooled_x, pooled_graph_index, pooled_edge_index


class GraphNetwork(nn.Module):
    """
    Message passing on the Voreen graph with a bottleneck, then the PMAHead readout. Called with a torch_geometric Batch
    (x node features, edge_index, pos voxel coordinates of the nodes, batch graph index); no edge features are read.
        layer 1               conv in_dim -> hidden_dim, BatchNorm, ReLU, dropout, on the full graph
        pooling               nodes pooled onto the voxel cells of cell_size (the latent grid of the SparseVAE), pool_to_cells
        layers 2 .. L - 1     conv hidden_dim -> hidden_dim, BatchNorm, ReLU, dropout, on the pooled graph
        layer L               linear conv hidden_dim -> bottleneck_dim (no BatchNorm, ReLU or dropout), on the pooled graph
        readout               Linear(bottleneck_dim, hidden_dim) per pooled node (no activation), PMAHead(hidden_dim)
    with L = num_layers >= 2.
    """

    def __init__(
        self,
        method,
        in_dim,
        num_outputs,
        hidden_dim,
        num_layers,
        bottleneck_dim,
        dropout,
        gatv2_heads,
        num_seed_points,
        heads,
        cell_size,
    ):
        super().__init__()
        if num_layers < 2:
            raise ValueError(f"num_layers must be at least 2, got {num_layers}.")
        dims = [in_dim] + [hidden_dim] * (num_layers - 1)
        self.convs = nn.ModuleList(build_conv(method, dims[i], dims[i + 1], gatv2_heads) for i in range(num_layers - 1))
        self.norms = nn.ModuleList(nn.BatchNorm1d(hidden_dim) for _ in range(num_layers - 1))
        self.dropout = nn.Dropout(dropout)
        self.output_conv = build_output_conv(method, hidden_dim, bottleneck_dim, gatv2_heads)
        self.expand = nn.Linear(bottleneck_dim, hidden_dim)
        self.head = PMAHead(hidden_dim, num_outputs, dropout, num_seed_points, heads)
        self.cell_size = cell_size

    def forward(self, batch):
        x = self.dropout(self.norms[0](self.convs[0](batch.x, batch.edge_index)).relu())
        x, graph_index, edge_index = pool_to_cells(x, batch.pos, batch.batch, batch.edge_index, self.cell_size)
        for conv, norm in zip(self.convs[1:], self.norms[1:]):
            x = self.dropout(norm(conv(x, edge_index)).relu())
        x = self.output_conv(x, edge_index)
        return self.head(self.expand(x), graph_index)


class TokenNetwork(nn.Module):
    """num_layers per-token Linear layers (no interaction between tokens) on the frozen SparseVAE tokens, then the PMAHead readout."""

    def __init__(self, in_dim, num_outputs, hidden_dim, num_layers, dropout, num_seed_points, heads):
        super().__init__()
        dims = [in_dim] + [hidden_dim] * num_layers
        self.linears = nn.ModuleList(nn.Linear(dims[i], dims[i + 1]) for i in range(num_layers))
        self.norms = nn.ModuleList(nn.BatchNorm1d(hidden_dim) for _ in range(num_layers))
        self.dropout = nn.Dropout(dropout)
        self.head = PMAHead(hidden_dim, num_outputs, dropout, num_seed_points, heads)

    def forward(self, batch):
        return self.forward_tokens(batch.x, batch.batch)

    def forward_tokens(self, x, graph_index):
        """Logits of the graphs from the token features x (T, in_dim) and the sorted graph index of the tokens."""
        for linear, norm in zip(self.linears, self.norms):
            x = self.dropout(norm(linear(x)).relu())
        return self.head(x, graph_index)


class ProjectedTokenNetwork(nn.Module):
    """
    TokenNetwork on tokens whose latent channels come from a trainable projection of the frozen SparseVAE encoder features. Called
    with a torch_geometric Batch with x = [feature_dim encoder features, Fourier columns]: Linear(feature_dim, latent_dim)
    on the first feature_dim columns, concatenated with the remaining columns, then the TokenNetwork. The projection starts
    at the given weight (latent_dim, feature_dim) and bias (latent_dim,).
    """

    def __init__(
        self, projection_weight, projection_bias, fourier_dim, num_outputs, hidden_dim, num_layers, dropout, num_seed_points, heads
    ):
        super().__init__()
        latent_dim, feature_dim = projection_weight.shape
        self.feature_dim = feature_dim
        self.tokens = TokenNetwork(latent_dim + fourier_dim, num_outputs, hidden_dim, num_layers, dropout, num_seed_points, heads)
        self.projection = nn.Linear(feature_dim, latent_dim)
        with torch.no_grad():
            self.projection.weight.copy_(projection_weight)
            self.projection.bias.copy_(projection_bias)

    def forward(self, batch):
        x = torch.cat([self.projection(batch.x[:, : self.feature_dim]), batch.x[:, self.feature_dim :]], dim=1)
        return self.tokens.forward_tokens(x, batch.batch)
