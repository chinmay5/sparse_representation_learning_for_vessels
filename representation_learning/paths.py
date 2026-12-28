"""
Output and cache layout of the representation-learning experiments, one root per task (insted, topcow, topaneu_saccular):

    outputs/representation_learning_multiseed/
        <task>/folds.json                            shared outer 3 folds
        <task>/results/<method>.json                 outer-test metrics of every seed and their mean / std over the seeds
        summary/                                     summary tables (summarize.py, ablations/transformer_ablation.py)
        analysis/                                    Voreen graph checks (graphs/check_alignment.py, graphs/analyze_extraction.py)
        logs/                                        run_all.sh logs

The REP_LEARNING_OUTPUT_ROOT environment variable overrides the output root (OUTPUT_ROOT), e.g. on the cluster. The caches
live on the data disk, one root per task (CACHE_ROOT/<task>/; the REP_LEARNING_CACHE_ROOT environment variable overrides
CACHE_ROOT, likewise):

    <data_root>/representation_learning_cache/<task>/
        sparse_coords_fullres.pkl                    full-resolution occupied-voxel coords (the source of the dense masks)
        graphs.pt                                    processed Voreen graphs (graphs/inputs.py)
        features/<features>/dense_grid_features_and_labels.pkl   frozen latent grids (the RF probe)
        features/<features>/tokens.pt                            frozen latent tokens (the readout)
        features/<features>/encoder_features.pt                  frozen encoder features before the output layer (the projection readout)
        features/dense_maisi/features_and_labels.pkl             dense MAISI latents

<features> is the feature name of our sparse VAE (features/sparse_vae.py get_feature_name) or dense_maisi. Result names
(results/<method>.json): rf_<features>, readout_<features> and readout_trainable_proj_<features> for our sparse VAE,
rf_dense_maisi / cnn_dense_maisi, resnet3d, vit3d, gin, gcn, sage, gatv2 (methods/registry.py).

The frozen VAE features of the RF probes are posterior samples, one fixed-seed draw per case (features/sampling.py), except
the imported INSTED dense MAISI cache (see README); the readout tokens are posterior means.
"""
import os

from environment_setup import PROJECT_ROOT_DIR, load_config

OUTPUT_ROOT = os.environ.get(
    "REP_LEARNING_OUTPUT_ROOT", os.path.join(PROJECT_ROOT_DIR, "outputs", "representation_learning_multiseed")
)
CACHE_ROOT = os.environ.get("REP_LEARNING_CACHE_ROOT") or os.path.join(
    load_config().data_root, "representation_learning_cache"
)


def task_root(task):
    return os.path.join(OUTPUT_ROOT, task)


def cache_root(task):
    return os.path.join(CACHE_ROOT, task)


def summary_dir():
    return os.path.join(OUTPUT_ROOT, "summary")


def analysis_dir():
    return os.path.join(OUTPUT_ROOT, "analysis")


def logs_dir():
    return os.path.join(OUTPUT_ROOT, "logs")


def folds_path(task):
    return os.path.join(task_root(task), "folds.json")


def results_path(task, method):
    return os.path.join(task_root(task), "results", f"{method}.json")


def sparse_coords_cache_path(task):
    return os.path.join(cache_root(task), "sparse_coords_fullres.pkl")


def graphs_cache_path(task):
    return os.path.join(cache_root(task), "graphs.pt")


def feature_cache_dir(task, features):
    return os.path.join(cache_root(task), "features", features)


def tokens_cache_path(task, features):
    return os.path.join(feature_cache_dir(task, features), "tokens.pt")


def encoder_features_cache_path(task, features):
    return os.path.join(feature_cache_dir(task, features), "encoder_features.pt")


def dense_maisi_features_path(task):
    return os.path.join(feature_cache_dir(task, "dense_maisi"), "features_and_labels.pkl")
