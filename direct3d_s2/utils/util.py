import importlib
import os
import pickle
import random
import numpy as np
import torch

def instantiate_from_config(config):
    if not "target" in config:
        if config == '__is_first_stage__':
            return None
        elif config == "__is_unconditional__":
            return None
        raise KeyError("Expected key `target` to instantiate.")
    return get_obj_from_str(config["target"])(**config.get("params", dict()))


def get_obj_from_str(string, reload=False):
    module, cls = string.rsplit(".", 1)
    if reload:
        module_imp = importlib.import_module(module)
        importlib.reload(module_imp)
    return getattr(importlib.import_module(module, package=None), cls)

def load_pickle(filename:str):
    with open(filename, 'rb') as f:
        data = pickle.load(f)
    return data

def save_pickle(data, filename:str):
    with open(filename, 'wb') as f:
        pickle.dump(data, f)

def set_reproducible_seed(seed: int = 42):
    """Fix all random seeds for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    # PyTorch RNGs
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # CuDNN deterministic settings (may slow things down)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Enforce use of only deterministic algorithms (PyTorch ≥1.8)
    # We disable this for now since some operations we use don't have deterministic implementations, and we want to allow them to run with a warning rather than erroring out. We can re-enable this in the future once all our operations have deterministic implementations.
    # torch.use_deterministic_algorithms(True)

    # (Optional) For CUDA: ensure workspace-config for certain backends
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
