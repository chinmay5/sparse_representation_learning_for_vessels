import os

from omegaconf import OmegaConf
import sys

PROJECT_ROOT_DIR = os.path.dirname(os.path.abspath(__file__))


def load_file_config():
    """
    Loads the project configuration files with OmegaConf, without command-line overrides.

    configs/cluster/ is used when SLURM_JOB_USER is set, configs/local/ otherwise. Its config.yaml lists
    the files of that directory to merge, in order.

    Returns:
        OmegaConf object: The merged configuration.
    """
    environment = "cluster" if os.getenv("SLURM_JOB_USER") is not None else "local"
    config_dir = os.path.join(PROJECT_ROOT_DIR, "configs", environment)
    print(f"Loading config from {config_dir}")
    file_names = OmegaConf.load(os.path.join(config_dir, "config.yaml"))
    cfg = OmegaConf.create()
    for file_name in file_names:
        cfg = OmegaConf.merge(cfg, OmegaConf.load(os.path.join(config_dir, file_name)))
    return cfg


def load_config():
    """
    Loads the project configuration files and merges the command-line key=value overrides (they win).
    """
    return OmegaConf.merge(load_file_config(), OmegaConf.from_cli(sys.argv[1:]))
