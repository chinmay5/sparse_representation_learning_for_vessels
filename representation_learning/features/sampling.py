"""
Fixed-seed posterior draws of the frozen VAE features (ours and dense MAISI).

Both encoders' sampling (mean + std * eps with eps from torch.randn_like, i.e. the global torch RNG) is wrapped in
seeded_posterior_draw(case_index), which seeds the RNG with SAMPLING_SEED + case_index and restores the previous RNG
state afterwards. A case's draw therefore depends only on its dataset index (and the encoder output), not on other
cases, earlier calls or the seed of the surrounding run, so a re-extraction with this module reproduces its cached features.
"""
from contextlib import contextmanager

import torch

SAMPLING_SEED = 0


@contextmanager
def seeded_posterior_draw(case_index):
    """Context in which torch.randn_like on CPU / the current CUDA device is seeded with SAMPLING_SEED + case_index."""
    devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(SAMPLING_SEED + case_index)
        yield
