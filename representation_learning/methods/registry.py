"""
The methods of representation_learning, their display names and result names.

    dense_rf                    random forest on the frozen dense MAISI VAE latents (flattened latent grid)
    dense_cnn                   3D conv head on the frozen dense MAISI VAE latent grid
    resnet3d, vit3d             MONAI ResNet / ViT trained end to end on the dense binary masks
    gin, gcn, sage, gatv2       message passing on the Voreen graph pooled onto the latent grid, 2-channel bottleneck, PMA readout
    sparse_vae_rf               random forest on the frozen sparse VAE latents (flattened latent grid)
    sparse_vae_readout          per-token layers and PMA readout on the frozen sparse VAE tokens
    sparse_vae_readout_trainable_proj   the same readout on a trainable 384 -> 2 projection of the frozen sparse VAE encoder features
"""
DENSE_FEATURES = "dense_maisi"  # feature name of the dense MAISI latents
# Feature names of the sparse VAE variants (features/sparse_vae.py FEATURE_NAMES): the default VAE with transformer blocks
# (model.type=sparse_vae_384) and the one without (model.type=sparse_vae_no_transformer_384).
DEFAULT_SPARSE_VAE_FEATURES = "sparse_vae_skel_recall_384"
NO_TRANSFORMER_SPARSE_VAE_FEATURES = "sparse_vae_no_transformer_skel_recall_384"

GRAPH_METHODS = ("gin", "gcn", "sage", "gatv2")
TOKEN_READOUT_METHODS = ("sparse_vae_readout", "sparse_vae_readout_trainable_proj")
METHOD_NAMES = {
    "dense_rf": "Dense + RF",
    "dense_cnn": "Dense + CNN Clf.",
    "resnet3d": "ResNet3D",
    "vit3d": "ViT",
    "gin": "GIN",
    "gcn": "GCN",
    "sage": "GraphSAGE",
    "gatv2": "GATv2",
    "sparse_vae_rf": "SparseVAE + RF",
    "sparse_vae_readout": "SparseVAE + Readout",
    "sparse_vae_readout_trainable_proj": "SparseVAE + Readout (FT)",
}
METHODS = tuple(METHOD_NAMES)


def result_name(method, sparse_vae_features):
    """
    Name of the result file results/<name>.json of a method; sparse_vae_features is the feature name of the sparse VAE
    variant (features/sparse_vae.py get_feature_name), which keeps the results of the VAE variants apart.
    """
    if method not in METHOD_NAMES:
        raise ValueError(f"Unknown method {method}; expected one of {METHODS}")
    if method == "dense_rf":
        return f"rf_{DENSE_FEATURES}"
    if method == "dense_cnn":
        return f"cnn_{DENSE_FEATURES}"
    if method == "sparse_vae_rf":
        return f"rf_{sparse_vae_features}"
    if method == "sparse_vae_readout":
        return f"readout_{sparse_vae_features}"
    if method == "sparse_vae_readout_trainable_proj":
        return f"readout_trainable_proj_{sparse_vae_features}"
    return method
