"""
Runners of the methods of representation_learning (methods/registry.py): each reads the inputs of one task and returns the
per-seed results that run.py writes. The protocol is the same for every method:
    seeds                       rep_learning.seeds (model initialisation, shuffle order, RF random_state)
    outer folds                 the 3 saved folds of the task; results per seed = mean over the folds
    torch methods               inner split of outer-train drawn with rep_learning.inner_split_seed (the same for every seed),
                                rep_learning.epochs epochs without early stopping, the epoch with the best inner-val score
                                (methods/training.py), no refit, scored once on the outer-test fold
    random forests              GridSearchCV over the grid of the task (methods/multiclass.py) scored by a 3-fold CV on
                                outer-train, refit on outer-train, scored once on the outer-test fold
A task can sweep the dropout and the weight decay of the dense CNN, graph and readout methods (REGULARISATION_GRID and
SWEEP_METHODS of experiments/<task>.py): every config is trained like a single run and the config of lowest inner-val score is
kept per seed and outer fold (results.py select_per_seed).
"""
import os
import time
from functools import partial

import numpy as np
import torch
from omegaconf import OmegaConf
from torch_geometric.loader import DataLoader as GraphDataLoader

from representation_learning.datasets.common import (
    CaseEncodingDataset,
    DenseFeatureDataset,
    DenseMaskDataset,
    custom_collate_fn,
)
from representation_learning.experiments.common import LATENT_STRIDE, check_feature_labels, load_mask_coords
from representation_learning.experiments.registry import TASK_MODULES
from representation_learning.features.dense_maisi import dense_maisi_xy
from representation_learning.features.matrix import load_probe_xy
from representation_learning.features.sparse_vae import get_feature_name, get_vae_checkpoint_path
from representation_learning.graphs.inputs import (
    append_mean_incident_radius,
    attach_labels,
    load_or_build_graphs,
    load_or_extract_encoder_features,
    load_or_extract_tokens,
    load_posterior_mean_projection,
    token_provenance,
)
from representation_learning.methods.fourier import replace_xyz_with_fourier
from representation_learning.methods.models import (
    BOTTLENECK_DIM,
    DENSE_LATENT_CHANNELS,
    DenseCNN,
    GraphNetwork,
    ProjectedTokenNetwork,
    TokenNetwork,
    build_monai_model,
)
from representation_learning.methods.registry import GRAPH_METHODS, TOKEN_READOUT_METHODS
from representation_learning.methods.training import (
    TrainingSetup,
    enable_deterministic_execution,
    forward_dense_grid,
    forward_features,
    forward_graph,
    run_seeds,
    set_seed,
)
from representation_learning.paths import dense_maisi_features_path, feature_cache_dir

RANDOM_FOREST_METHODS = ("dense_rf", "sparse_vae_rf")
MONAI_METHODS = ("resnet3d", "vit3d")
# Methods with a dropout and a weight decay that a task can sweep (run_dense_cnn, run_graph_method).
REGULARISED_METHODS = ("dense_cnn", *GRAPH_METHODS, *TOKEN_READOUT_METHODS)


def seeds_of(cfg):
    return [int(seed) for seed in cfg.rep_learning.seeds]


def folds_of(cfg, cases):
    """The outer folds of the task, the first rep_learning.max_folds of them for smoke tests."""
    max_folds = cfg.rep_learning.max_folds
    return cases.folds if max_folds is None else cases.folds[: int(max_folds)]


def regularisation_grid(cases, method):
    """The (dropout, weight decay) configs the task sweeps for the method, or None if it does not."""
    task_module = TASK_MODULES[cases.task_name]
    return task_module.REGULARISATION_GRID if method in task_module.SWEEP_METHODS else None


def default_regularisation(cfg, cases, method):
    """(dropout, weight decay) of a regularised method of a task without a sweep for it (the task's dense CNN settings or the package graph config); None for the other methods."""
    if method not in REGULARISED_METHODS:
        return None
    if method == "dense_cnn":
        settings = TASK_MODULES[cases.task_name].DENSE_CNN_SETTINGS
        return settings["dropout"], settings["weight_decay"]
    graph = cfg.rep_learning.graph
    return float(graph.model.dropout), float(graph.training.weight_decay)


def method_settings(cfg, cases, method):
    """What the result of a method depends on, as stored in its JSON and compared against an existing result."""
    rep = cfg.rep_learning
    task_module = TASK_MODULES[cases.task_name]
    settings = {
        "task": cases.task_name,
        "method": method,
        "num_cases": len(cases.mask_paths),
        "seeds": seeds_of(cfg),
        "max_folds": None if rep.max_folds is None else int(rep.max_folds),
    }
    if method not in RANDOM_FOREST_METHODS:
        settings.update(
            epochs=int(rep.epochs),
            inner_val_fraction=float(rep.inner_val_fraction),
            inner_split_seed=int(rep.inner_split_seed),
        )
    if method in ("dense_rf", "dense_cnn"):
        settings["features"] = "dense_maisi"
    if method == "sparse_vae_rf":
        settings["features"] = get_feature_name(cfg)
        settings["vae"] = token_provenance(cfg)
    if method == "dense_cnn":
        settings["dense_cnn"] = {**task_module.DENSE_CNN_SETTINGS, **OmegaConf.to_container(rep.dense_cnn)}
        settings["network"] = {
            "input": "flattened (X, Y, Z, C) latent -> (C, X, Y, Z)",
            "convs": [{"out_channels": 32, "kernel": 3, "padding": 1}, {"out_channels": 64, "kernel": 3, "padding": 1}],
            "norm": "BatchNorm3d",
            "activation": "ReLU",
            "pooling": "AdaptiveAvgPool3d(1)",
            "classifier": "Dropout(dropout) -> Linear(64, num_outputs)",
        }
    if method in MONAI_METHODS:
        settings["monai"] = {**task_module.MONAI_SETTINGS[method], **OmegaConf.to_container(rep.monai)}
    if method in GRAPH_METHODS or method in TOKEN_READOUT_METHODS:
        settings["graph"] = OmegaConf.to_container(rep.graph)
        settings["input"] = token_provenance(cfg) if method in TOKEN_READOUT_METHODS else {"graph_dir": cases.graph_dir}
    if method in GRAPH_METHODS:
        settings["network"] = {
            "node_features": "fourier(xyz), degree, mean incident avg_radius",
            "edge_features": "none",
            "pooling_cell_size": LATENT_STRIDE,
            "bottleneck_dim": BOTTLENECK_DIM,
        }
    if method == "sparse_vae_readout_trainable_proj":
        settings["network"] = {"projection": "Linear(384, 2) from the posterior-mean rows of the encoder output layer, trained with the readout"}
    grid = regularisation_grid(cases, method)
    if grid is not None:
        settings["regularisation_grid"] = grid
        if "graph" in settings:  # the grid replaces these two values of the config
            del settings["graph"]["model"]["dropout"], settings["graph"]["training"]["weight_decay"]
    return settings


# ---- frozen-feature inputs ----


def load_dense_maisi_features(cfg, cases):
    """(x, y) of the dense MAISI latents of the cases (flattened latent), extracted on first use."""
    # Imported here: the dense VAE module sets global cuDNN / dynamo flags on import; the other methods never load it.
    from representation_learning.features.dense_maisi_extract import DENSE_MAISI_CHECKPOINT_PATH, get_dense_maisi_features

    dataset = TASK_MODULES[cases.task_name].DENSE_INPUT_DATASET(cfg)
    if dataset.data != cases.mask_paths:
        raise ValueError(f"The dense MAISI input files differ from the {cases.task_name} cases (or their order).")
    cached = get_dense_maisi_features(DENSE_MAISI_CHECKPOINT_PATH, dataset, dense_maisi_features_path(cases.task_name))
    x, y = dense_maisi_xy(cached)
    check_feature_labels(cases, y, "dense MAISI")
    return x, y


def load_sparse_vae_features(cfg, cases):
    """(x, y) of the sparse VAE latent grids of the cases (flattened in (X,Y,Z,C) order), extracted on first use."""
    features = get_feature_name(cfg)
    dataset = CaseEncodingDataset(cases.mask_paths, cases.labels, load_mask_coords(cases))
    cache_path = os.path.join(feature_cache_dir(cases.task_name, features), "dense_grid_features_and_labels.pkl")
    x, y = load_probe_xy(get_vae_checkpoint_path(cfg), dataset, cases.latent_grid_size, cache_path)
    check_feature_labels(cases, y, "sparse VAE")
    return x, y


# ---- runners: (per-seed results) ----


def run_random_forest(cfg, cases, method):
    """RF probe on the flattened latent grid of the dense MAISI VAE or our sparse VAE."""
    x, y = load_dense_maisi_features(cfg, cases) if method == "dense_rf" else load_sparse_vae_features(cfg, cases)
    folds = folds_of(cfg, cases)
    per_seed = []
    for seed in seeds_of(cfg):
        start = time.time()
        set_seed(seed)
        results = cases.task.run_linear_probe_crossval(x, y, folds, random_state=seed)
        per_seed.append({"seed": seed, **results, "seconds": time.time() - start})
        print(f"{cases.task_name} {method} seed {seed} done in {time.time() - start:.0f} s", flush=True)
    return per_seed


def check_latent_layout(cases, x):
    """The latent grid (X, Y, Z) of the cases; raises unless the flattened rows are exactly X * Y * Z * DENSE_LATENT_CHANNELS long."""
    # cases.latent_grid_size uses the sparse VAE stride (8); the dense MAISI VAE also downsamples by 8.
    grid_size_xyz = tuple(cases.latent_grid_size)
    expected_dim = int(np.prod(grid_size_xyz)) * DENSE_LATENT_CHANNELS
    if x.shape[1] != expected_dim:
        raise ValueError(
            f"Dense latent rows have {x.shape[1]} values, expected {expected_dim} = {grid_size_xyz} x {DENSE_LATENT_CHANNELS} channels."
        )
    return grid_size_xyz


def run_dense_cnn(cfg, cases, device, dropout, weight_decay):
    """3D conv head on the latent grid of the dense MAISI VAE."""
    dense_cnn = cfg.rep_learning.dense_cnn
    settings = TASK_MODULES[cases.task_name].DENSE_CNN_SETTINGS
    x, _ = load_dense_maisi_features(cfg, cases)
    grid_size_xyz = check_latent_layout(cases, x)
    enable_deterministic_execution(allow_tf32=bool(dense_cnn.allow_tf32))
    dataset = DenseFeatureDataset(feature_matrix=x, labels=cases.labels)
    setup = TrainingSetup(
        dataset=dataset,
        build_model=partial(
            DenseCNN,
            grid_size_xyz=grid_size_xyz,
            in_channels=DENSE_LATENT_CHANNELS,
            num_outputs=cases.num_outputs,
            dropout=dropout,
        ),
        forward_fn=forward_features,
        label_key="label",
        lr=settings["lr"],
        weight_decay=weight_decay,
        batch_size=int(dense_cnn.batch_size),
        num_workers=int(dense_cnn.num_workers),
    )
    return run_torch_method(cfg, cases, setup, device, "dense_cnn")


def run_monai(cfg, cases, method, device):
    """MONAI ResNet / ViT trained end to end on the dense binary masks."""
    monai = cfg.rep_learning.monai
    settings = TASK_MODULES[cases.task_name].MONAI_SETTINGS[method]
    # The ResNet max-pool backward has no deterministic CUDA kernel (enable_deterministic_execution); the ViT runs strict.
    enable_deterministic_execution(allow_tf32=bool(monai.allow_tf32), warn_only=method == "resnet3d")
    setup = TrainingSetup(
        dataset=DenseMaskDataset(cases.mask_paths, cases.labels, load_mask_coords(cases), cases.volume_size_xyz),
        build_model=partial(build_monai_model, num_classes=cases.num_outputs, **settings["model"]),
        forward_fn=forward_dense_grid,
        label_key="label",
        lr=settings["lr"],
        weight_decay=settings["weight_decay"],
        batch_size=settings["batch_size"],
        num_workers=int(monai.num_workers),
        collate_fn=custom_collate_fn,
        drop_last_train=settings["drop_last_train"],
    )
    return run_torch_method(cfg, cases, setup, device, method)


def graph_network_inputs(cases, graph, method, dropout):
    """(Voreen graphs, constructor of GraphNetwork): node features Fourier xyz, degree and the mean incident radius."""
    data = attach_labels(load_or_build_graphs(cases), cases.labels)
    replace_xyz_with_fourier(data, xyz_first=True, num_frequencies=int(graph.positional_encoding.num_frequencies))
    append_mean_incident_radius(data)
    return data, partial(
        GraphNetwork,
        method=method,
        in_dim=data[0].x.shape[1],
        num_outputs=cases.num_outputs,
        hidden_dim=int(graph.model.hidden_dim),
        num_layers=int(graph.model.num_layers),
        bottleneck_dim=BOTTLENECK_DIM,
        dropout=dropout,
        gatv2_heads=int(graph.model.gatv2_heads),
        num_seed_points=int(graph.readout.num_seed_points),
        heads=int(graph.readout.heads),
        cell_size=LATENT_STRIDE,
    )


def token_readout_inputs(cfg, cases, device, dropout):
    """(frozen SparseVAE tokens, constructor of TokenNetwork): token features the latent channels and Fourier xyz."""
    graph = cfg.rep_learning.graph
    data = attach_labels(load_or_extract_tokens(cfg, cases, device), cases.labels)
    replace_xyz_with_fourier(data, xyz_first=False, num_frequencies=int(graph.positional_encoding.num_frequencies))
    return data, partial(
        TokenNetwork,
        in_dim=data[0].x.shape[1],
        num_outputs=cases.num_outputs,
        hidden_dim=int(graph.model.hidden_dim),
        num_layers=int(graph.model.num_layers),
        dropout=dropout,
        num_seed_points=int(graph.readout.num_seed_points),
        heads=int(graph.readout.heads),
    )


def projection_readout_inputs(cfg, cases, device, dropout):
    """(frozen SparseVAE encoder features, constructor of ProjectedTokenNetwork): token features the encoder features and Fourier xyz."""
    graph = cfg.rep_learning.graph
    data = attach_labels(load_or_extract_encoder_features(cfg, cases, device), cases.labels)
    replace_xyz_with_fourier(data, xyz_first=False, num_frequencies=int(graph.positional_encoding.num_frequencies))
    projection_weight, projection_bias = load_posterior_mean_projection(cfg)
    feature_dim = projection_weight.shape[1]
    return data, partial(
        ProjectedTokenNetwork,
        projection_weight=projection_weight,
        projection_bias=projection_bias,
        fourier_dim=data[0].x.shape[1] - feature_dim,
        num_outputs=cases.num_outputs,
        hidden_dim=int(graph.model.hidden_dim),
        num_layers=int(graph.model.num_layers),
        dropout=dropout,
        num_seed_points=int(graph.readout.num_seed_points),
        heads=int(graph.readout.heads),
    )


def run_graph_method(cfg, cases, method, device, dropout, weight_decay):
    """
    Message passing on the Voreen graphs (gin, gcn, sage, gatv2), or per-token layers on the frozen SparseVAE tokens
    (sparse_vae_readout) or on a trainable projection of its encoder features (sparse_vae_readout_trainable_proj); PMA readout.
    """
    graph = cfg.rep_learning.graph
    torch.set_num_threads(int(graph.training.num_threads))
    enable_deterministic_execution(allow_tf32=bool(graph.allow_tf32))
    if method == "sparse_vae_readout":
        data, build_model = token_readout_inputs(cfg, cases, device, dropout)
    elif method == "sparse_vae_readout_trainable_proj":
        data, build_model = projection_readout_inputs(cfg, cases, device, dropout)
    else:
        data, build_model = graph_network_inputs(cases, graph, method, dropout)
    setup = TrainingSetup(
        dataset=data,
        build_model=build_model,
        forward_fn=forward_graph,
        label_key="y",
        lr=float(graph.training.lr),
        weight_decay=weight_decay,
        batch_size=int(graph.training.batch_size),
        num_workers=0,
        loader_cls=GraphDataLoader,
    )
    return run_torch_method(cfg, cases, setup, device, method)


def run_torch_method(cfg, cases, setup, device, name):
    rep = cfg.rep_learning
    return run_seeds(
        setup=setup,
        task=cases.task,
        labels=cases.labels,
        folds=folds_of(cfg, cases),
        seeds=seeds_of(cfg),
        num_epochs=int(rep.epochs),
        inner_val_fraction=float(rep.inner_val_fraction),
        inner_split_seed=int(rep.inner_split_seed),
        device=device,
        name=f"{cases.task_name} {name}",
    )
