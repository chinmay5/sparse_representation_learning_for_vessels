"""
Extraction of the dense MAISI-style VAE baseline (dense_conv_baseline) latents for INSTED, TopCoW and TopAneu.

Every task stores a posterior SAMPLE z_mu + z_sigma * eps (vae.sampling), one fixed-seed
draw per case (features/sampling.py), like our sparse VAE features (features/sparse_vae.py). INSTED (640x640x832),
TopCoW and TopAneu (320x320x320) are encoded directly.
Cache format (read by features/dense_maisi.py): list of (latent_2_dim (M,2), flattened latent (1,D), label).

The dense MAISI methods call get_dense_maisi_features themselves (extracting on first use), so running this module
directly is only needed to precompute the cache, from the repository root:
    python -m representation_learning.features.dense_maisi_extract rep_learning.task=topcow

The 640x640x832 INSTED volumes need a >48 GB GPU, so INSTED is extracted on the SLURM cluster (load_config() then reads
configs/cluster/), with the cluster checkpoint and an output path there:
    python -m representation_learning.features.dense_maisi_extract rep_learning.task=insted dense_maisi.checkpoint=<dense VAE checkpoint> dense_maisi.out=<cluster dir>/features_and_labels.pkl
then both <out> and <out>.basenames.txt are copied to the local paths.dense_maisi_features_path("insted")
(<CACHE_ROOT>/insted/features/dense_maisi/features_and_labels.pkl and features_and_labels.pkl.basenames.txt).
On load, the sidecar puts the rows in the local dataset.data order.

An INSTED cache copied from elsewhere is used as is: its rows are in the order of the .basenames.txt sidecar next to
the cache (row count and sample names are checked against the dataset), and its posterior draws need not be this
module's fixed-seed ones. The current INSTED cache was extracted outside this module (fp16 encoder, same checkpoint and
inputs); re-extracting with this module gives different latents, so keep it to reproduce the INSTED dense MAISI results.
"""
import os
import pickle

os.environ["SPARSE_ATTN_BACKEND"] = "xformers"

import torch
from tqdm import tqdm

from dense_conv_baseline.inference_vae_dense import DenseVAEWrapper
from environment_setup import PROJECT_ROOT_DIR
from representation_learning.config import load_rep_config
from representation_learning.experiments.registry import TASK_MODULES
from representation_learning.features.sampling import seeded_posterior_draw
from representation_learning.paths import dense_maisi_features_path

DENSE_MAISI_CHECKPOINT_PATH = os.path.join(
    PROJECT_ROOT_DIR, "outputs", "dense_vae_training_more_compressed_skel_recall_lambda_1", "checkpoints", "best.ckpt"
)


def _encode_posterior_sample(vae, dense_input, label):
    """Posterior sample (as 2-d sites and flattened); the caller seeds the draw (seeded_posterior_draw)."""
    z = vae.sampling(*vae.encode(dense_input))
    z = z.squeeze(0).permute(1, 2, 3, 0).contiguous()
    latent_2_dim = z.view(-1, 2).cpu().numpy()
    latent_flattened = z.view(1, -1).cpu().numpy()
    return latent_2_dim, latent_flattened, label


def _basenames_path(cache_path):
    """Sidecar with the sample basenames (one per line) in the order of the cache rows."""
    return f"{cache_path}.basenames.txt"


def _cache_row_order(cache_path, dataset):
    """
    Indices of the cache rows in dataset.data order, from the cache's basenames sidecar (written on extraction), or
    None if the rows are already in that order. A cache extracted on another machine (the full 640x640x832 INSTED
    volumes need a >48 GB GPU) can list the same files in another order, as dataset.data is an unsorted glob.
    Raises if the sidecar lists other samples than dataset.data. Caches without a sidecar are not checked (None).
    """
    sidecar = _basenames_path(cache_path)
    if not os.path.exists(sidecar):
        return None
    with open(sidecar, "r", encoding="utf-8") as f:
        saved = f.read().split()
    expected = [os.path.basename(p) for p in dataset.data]
    if saved == expected:
        return None
    if len(set(saved)) != len(saved) or sorted(saved) != sorted(expected):
        raise ValueError(f"Rows of {cache_path} (listed in {sidecar}) do not match the dataset files.")
    row_of = {name: row for row, name in enumerate(saved)}
    return [row_of[name] for name in expected]


@torch.inference_mode()
def _get_or_extract_features(checkpoint_path, dataset, cache_path, encode_fn):
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    if os.path.exists(cache_path):
        print(f"Loading cached features and labels from {cache_path}...")
        row_order = _cache_row_order(cache_path, dataset)
        with open(cache_path, "rb") as f:
            cached = pickle.load(f)
        if not isinstance(cached, list):
            raise ValueError(f"Invalid cache format in {cache_path}: expected list, got {type(cached)}")
        if row_order is None:
            return cached
        if len(cached) != len(row_order):
            raise ValueError(f"{cache_path} has {len(cached)} rows but its sidecar lists {len(row_order)} samples.")
        print(f"Reordering the rows of {cache_path} into the dataset file order.")
        return [cached[row] for row in row_order]  # each row keeps its label
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vae_wrapper = DenseVAEWrapper(checkpoint_path=checkpoint_path, device=device)

    latent_feat_with_labels_list = []
    for idx in tqdm(range(len(dataset)), desc="Extracting dense MAISI features"):
        sample = dataset[idx]
        dense_input = torch.as_tensor(sample["dense_input"]).unsqueeze(0).to(device=device, dtype=vae_wrapper.vae_dtype).contiguous(memory_format=torch.channels_last_3d)  # (1,1,X,Y,Z)
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=vae_wrapper.vae_dtype), seeded_posterior_draw(idx):
            latent_feat_with_labels_list.append(encode_fn(vae_wrapper.vae, dense_input, sample["label"]))
        torch.cuda.empty_cache()
    tmp_cache_path = f"{cache_path}.tmp"
    with open(tmp_cache_path, "wb") as f:
        pickle.dump(latent_feat_with_labels_list, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(_basenames_path(cache_path), "w", encoding="utf-8") as f:
        f.write("\n".join(os.path.basename(p) for p in dataset.data) + "\n")
    os.replace(tmp_cache_path, cache_path)
    print(f"Saved extracted features and labels to cache: {cache_path}")
    return latent_feat_with_labels_list


def get_dense_maisi_features(checkpoint_path, dataset, cache_path):
    """The cached (latent_2_dim, flattened latent, label) list of the dataset (a task's DENSE_INPUT_DATASET), extracted on first use."""
    return _get_or_extract_features(checkpoint_path, dataset, cache_path, _encode_posterior_sample)


if __name__ == "__main__":
    cfg = load_rep_config()
    task_module = TASK_MODULES[cfg.rep_learning.task]
    get_dense_maisi_features(
        cfg.dense_maisi.checkpoint or DENSE_MAISI_CHECKPOINT_PATH,
        task_module.DENSE_INPUT_DATASET(cfg),
        cfg.dense_maisi.out or dense_maisi_features_path(task_module.TASK_NAME),
    )
