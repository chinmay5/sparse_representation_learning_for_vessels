"""
Transformer ablation: our sparse VAE with and without transformer blocks, through the RF probe, the readout on the
frozen features and the readout with a trainable projection (Readout + FT), on INSTED, TopCoW and TopAneu.

Run from the repository root (the GPU is chosen through CUDA_VISIBLE_DEVICES; settings in transformer_ablation.yaml):
    CUDA_VISIBLE_DEVICES=0 python -m ablations.transformer_ablation
    python -m ablations.transformer_ablation transformer_ablation.summarize_only=true   # only write the table from saved results
    python -m ablations.transformer_ablation transformer_ablation.dry_run=true          # only print the commands

For every task this runs representation_learning.prepare and representation_learning.run (methods sparse_vae_rf,
sparse_vae_readout and sparse_vae_readout_trainable_proj) with the override model.type=<VAE variant> for both variants: the default VAE (sparse_vae_384, with
transformer; checkpoint vae_checkpoint of the project config) and the one without transformer blocks
(sparse_vae_no_transformer_384; checkpoint vae_no_transformer_checkpoint of the project config). Both are trained by
train_vae.py with the same loss, so the two rows differ only in the transformer blocks. The results are
results/rf_<features>.json, results/readout_<features>.json and results/readout_trainable_proj_<features>.json of every task (representation_learning/paths.py; the main
pipeline's results of the default VAE are the "with transformer" rows). The table (transformer_ablation_table.md / .tex and
transformer_ablation_summary.csv in summary_dir()) is also written by representation_learning.summarize.
"""
import os
import subprocess
import sys

from omegaconf import OmegaConf

from environment_setup import PROJECT_ROOT_DIR
from representation_learning.experiments.registry import TASK_NAMES
from representation_learning.paths import summary_dir
from representation_learning.summarize import write_transformer_ablation

LOCAL_CONFIG_PATH = os.path.join(PROJECT_ROOT_DIR, "ablations", "transformer_ablation.yaml")
WITH_TRANSFORMER = "sparse_vae_384"
WITHOUT_TRANSFORMER = "sparse_vae_no_transformer_384"
METHODS = ("sparse_vae_rf", "sparse_vae_readout", "sparse_vae_readout_trainable_proj")


def prepare_command(task, model_type):
    return [
        sys.executable, "-m", "representation_learning.prepare", f"rep_learning.task={task}", f"model.type={model_type}",
    ]


def run_command(task, model_type, method):
    return [
        sys.executable, "-m", "representation_learning.run", f"rep_learning.task={task}", f"rep_learning.method={method}",
        f"model.type={model_type}",
    ]


def commands():
    """Every command of the ablation, per task: prepare then run, for both VAE variants."""
    for task in TASK_NAMES:
        for model_type in (WITH_TRANSFORMER, WITHOUT_TRANSFORMER):
            yield prepare_command(task, model_type)
            for method in METHODS:
                yield run_command(task, model_type, method)


def main():
    cfg = OmegaConf.merge(OmegaConf.load(LOCAL_CONFIG_PATH), OmegaConf.from_cli(sys.argv[1:]))
    settings = cfg.transformer_ablation
    if not settings.summarize_only:
        for command in commands():
            print(" ".join(command))
            if not settings.dry_run:
                subprocess.run(command, check=True)
    if not settings.dry_run:
        write_transformer_ablation(summary_dir())


if __name__ == "__main__":
    main()
