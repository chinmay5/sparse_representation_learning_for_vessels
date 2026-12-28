"""
Runs one method on one task with every seed and writes <paths.OUTPUT_ROOT>/<task>/results/<method result name>.json (layout
in paths.py; methods and protocol in methods/registry.py and runners.py). From the repository root, settings in
representation_learning/config.yaml (OmegaConf dotlist overrides after the module name):
    python -m representation_learning.run rep_learning.task=insted rep_learning.method=gin
    python -m representation_learning.run rep_learning.task=topcow rep_learning.method=sparse_vae_rf model.type=sparse_vae_no_transformer_384
A task can sweep the dropout and weight decay of some methods (experiments/topcow.py): the result then holds the configs selected per
seed and outer fold by the inner-val loss ("summary", "per_seed") and the results of every config ("per_config").
A result that exists with the current settings is left as it is; one made with other settings raises.
"""
import os

os.environ["SPARSE_ATTN_BACKEND"] = "xformers"

import time

import torch

from representation_learning.config import load_rep_config
from representation_learning.experiments.registry import load_case_table
from representation_learning.features.sparse_vae import get_feature_name
from representation_learning.methods.registry import GRAPH_METHODS, METHODS, TOKEN_READOUT_METHODS, result_name
from representation_learning.paths import results_path
from representation_learning.results import (
    as_json_value,
    check_existing_result,
    select_per_seed,
    summarize_over_seeds,
    write_json_atomically,
)
from representation_learning.runners import (
    MONAI_METHODS,
    default_regularisation,
    method_settings,
    regularisation_grid,
    run_dense_cnn,
    run_graph_method,
    run_monai,
    run_random_forest,
)


def run_method(cfg, cases, method, device, regularisation):
    """Per-seed results of the method; regularisation: (dropout, weight decay) of the dense CNN, graph and readout methods, None for the others."""
    if method in ("dense_rf", "sparse_vae_rf"):
        return run_random_forest(cfg, cases, method)
    if method == "dense_cnn":
        return run_dense_cnn(cfg, cases, device, *regularisation)
    if method in MONAI_METHODS:
        return run_monai(cfg, cases, method, device)
    if method in GRAPH_METHODS or method in TOKEN_READOUT_METHODS:
        return run_graph_method(cfg, cases, method, device, *regularisation)
    raise ValueError(f"Unknown method {method}; expected one of {METHODS}")


def run_regularisation_sweep(cfg, cases, method, device, grid):
    """
    {"summary", "per_seed", "per_config"}: the results of the configs selected per seed and outer fold by the inner-val score,
    and the dropout, weight decay, summary and per-seed results of every config of the grid.
    """
    per_config = []
    for dropout, weight_decay in grid:
        print(f"Regularisation config: dropout {dropout}, weight decay {weight_decay}", flush=True)
        per_seed = run_method(cfg, cases, method, device, (dropout, weight_decay))
        per_config.append(
            {"dropout": dropout, "weight_decay": weight_decay, "summary": summarize_over_seeds(per_seed), "per_seed": per_seed}
        )
    selected = select_per_seed(cases.task, per_config)
    return {"summary": summarize_over_seeds(selected), "per_seed": selected, "per_config": per_config}


def main():
    cfg = load_rep_config()
    task, method = cfg.rep_learning.task, cfg.rep_learning.method
    if method not in METHODS:
        raise ValueError(f"Unknown method {method}; expected one of {METHODS}")
    cases = load_case_table(cfg, task)
    path = results_path(task, result_name(method, get_feature_name(cfg)))
    settings = as_json_value(method_settings(cfg, cases, method))
    if os.path.exists(path):
        check_existing_result(path, settings)
        print(f"{path} exists with the current settings; nothing to do.")
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"{task} / {method}: {len(cases.mask_paths)} cases, seeds {settings['seeds']}", flush=True)

    start = time.time()
    grid = regularisation_grid(cases, method)
    if grid is None:
        per_seed = run_method(cfg, cases, method, device, default_regularisation(cfg, cases, method))
        outcome = {"summary": summarize_over_seeds(per_seed), "per_seed": per_seed}
    else:
        outcome = run_regularisation_sweep(cfg, cases, method, device, grid)
    write_json_atomically(
        {"task": task, "method": method, "settings": settings, "seconds": time.time() - start, **outcome}, path
    )
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
