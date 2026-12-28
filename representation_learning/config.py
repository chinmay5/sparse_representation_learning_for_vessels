"""Package configuration of representation_learning: config.yaml merged underneath the project config."""
import os

from omegaconf import OmegaConf

from environment_setup import PROJECT_ROOT_DIR, load_config

PACKAGE_CONFIG_PATH = os.path.join(PROJECT_ROOT_DIR, "representation_learning", "config.yaml")


def load_rep_config():
    """
    The package config merged with the project config (data paths, VAE checkpoints, model.type); the project loader
    applies the command-line dotlist, which wins.
    """
    return OmegaConf.merge(OmegaConf.load(PACKAGE_CONFIG_PATH), load_config())
