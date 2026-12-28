"""
Anatomy classifier used as the feature extractor for FID / KID / PRDC.

A small 3D CNN is trained to predict one of four anatomical labels from a binary
mask. Its penultimate embedding (EMBEDDING_DIM) is the feature space in which the
generated and real distributions are compared.

Labels (from the dataset prefix of the filename):
  0 airway                 atm, aiib, aeropath
  1 cerebral_vessel        costa
  2 pulmonary_artery       hipas, parse
  3 pulmonary_artery_vein  pulmonary_av

Input: the full-resolution mask in the model XYZ frame, average-pooled by
DOWNSAMPLE_FACTOR so every input voxel holds the occupied fraction of its block
(thin vessels stay visible as small non-zero values).

Train with:  python -m metrics.anatomy_classifier
"""

import json
import os
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from environment_setup import PROJECT_ROOT_DIR

ANATOMY_CLASSES = ("airway", "cerebral_vessel", "pulmonary_artery", "pulmonary_artery_vein")
# Checked in order, so the longer "pulmonary_av" prefix wins over shorter ones.
SOURCE_PREFIX_TO_LABEL = (
    ("pulmonary_av", 3),
    ("atm", 0),
    ("aiib", 0),
    ("aeropath", 0),
    ("costa", 1),
    ("hipas", 2),
    ("parse", 2),
)
DOWNSAMPLE_FACTOR = 4
EMBEDDING_DIM = 128
CLASSIFIER_DIR = os.path.join(PROJECT_ROOT_DIR, "outputs", "anatomy_classifier")
CLASSIFIER_CKPT = os.path.join(CLASSIFIER_DIR, "best.pt")

# Training hyper-parameters
EPOCHS = 40
BATCH_SIZE = 8
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
MAX_SHIFT = 12  # random translation (in downsampled voxels) used as augmentation
SEED = 0


def anatomy_label(filename: str) -> int:
    name = os.path.basename(filename)
    for prefix, label in SOURCE_PREFIX_TO_LABEL:
        if name.startswith(prefix + "_"):
            return label
    raise ValueError(f"No anatomy label for {name}")


def downsample_occupancy(coords: np.ndarray, shape: Sequence[int], factor: int = DOWNSAMPLE_FACTOR) -> np.ndarray:
    """Average-pool a sparse binary mask given by (K, 3) voxel coords to a dense float16 grid."""
    low_shape = tuple(-(-int(s) // factor) for s in shape)
    low = np.asarray(coords, dtype=np.int64) // factor
    flat = np.ravel_multi_index(low.T, low_shape)
    counts = np.bincount(flat, minlength=int(np.prod(low_shape)))
    return (counts / float(factor ** 3)).astype(np.float16).reshape(low_shape)


def _conv_block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv3d(c_in, c_out, 3, stride=2, padding=1, bias=False),
        nn.BatchNorm3d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv3d(c_out, c_out, 3, padding=1, bias=False),
        nn.BatchNorm3d(c_out),
        nn.ReLU(inplace=True),
    )


class AnatomyClassifier(nn.Module):
    def __init__(self, channels: Sequence[int] = (16, 32, 64, 128, 256), num_classes: int = len(ANATOMY_CLASSES)):
        super().__init__()
        blocks, c_in = [], 1
        for c_out in channels:
            blocks.append(_conv_block(c_in, c_out))
            c_in = c_out
        self.encoder = nn.Sequential(*blocks)
        self.embedding = nn.Sequential(nn.Linear(c_in, EMBEDDING_DIM), nn.ReLU(inplace=True))
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(EMBEDDING_DIM, num_classes))

    def features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.encoder(x)
        return self.embedding(x.mean(dim=(2, 3, 4)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def load_classifier(checkpoint_path: str = CLASSIFIER_CKPT, device: str = "cuda") -> AnatomyClassifier:
    model = AnatomyClassifier()
    state = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(state["model"])
    return model.to(device).eval()


@torch.no_grad()
def extract_features(model: AnatomyClassifier, reps: List, device: str = "cuda", batch_size: int = 8) -> np.ndarray:
    """Embeddings (N, EMBEDDING_DIM) for `BinaryVolumeRep`s in the model XYZ frame."""
    model.eval()
    features = []
    for start in tqdm(range(0, len(reps), batch_size), desc="Classifier features", unit="batch"):
        batch = [downsample_occupancy(rep.coords(), rep.shape) for rep in reps[start:start + batch_size]]
        x = torch.from_numpy(np.stack(batch)[:, None]).to(device=device, dtype=torch.float32)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            features.append(model.features(x).float().cpu().numpy())
    return np.concatenate(features).astype(np.float64)


# =========================
# Training
# =========================

def _load_split(cfg, split: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    from voxel_dataset import NiftiSegOccupancyDatasetSparse

    dataset = NiftiSegOccupancyDatasetSparse(cfg=cfg, split=split, augment=False)
    volumes, labels, names = [], [], []
    for filename in tqdm(dataset.files, desc=f"Downsampling {split}", unit="file"):
        item = dataset.data_cache[filename]
        volumes.append(downsample_occupancy(item["sparse_index"], item["resolution"]))
        labels.append(anatomy_label(filename))
        names.append(os.path.basename(filename))
    return np.stack(volumes), np.asarray(labels, dtype=np.int64), names


def _random_shift(x: torch.Tensor, max_shift: int) -> torch.Tensor:
    """Translate each volume by a random integer offset per axis, filling with zeros."""
    out = torch.zeros_like(x)
    for b in range(x.shape[0]):
        src, dst = [slice(None)] * 2, [slice(None)] * 2
        for dim in range(2, 5):
            size = x.shape[dim]
            s = int(torch.randint(-max_shift, max_shift + 1, (1,)))
            src.append(slice(max(0, -s), size - max(0, s)))
            dst.append(slice(max(0, s), size - max(0, -s)))
        out[b][tuple(dst[1:])] = x[b][tuple(src[1:])]
    return out


@torch.no_grad()
def _evaluate(model, volumes, labels, device) -> Dict:
    model.eval()
    predictions, losses = [], []
    for start in range(0, len(volumes), BATCH_SIZE):
        x = torch.from_numpy(volumes[start:start + BATCH_SIZE, None]).to(device=device, dtype=torch.float32)
        y = torch.from_numpy(labels[start:start + BATCH_SIZE]).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(x).float()
        losses.append(F.cross_entropy(logits, y, reduction="sum").item())
        predictions.append(logits.argmax(1).cpu().numpy())
    predictions = np.concatenate(predictions)
    confusion = np.zeros((len(ANATOMY_CLASSES),) * 2, dtype=np.int64)
    np.add.at(confusion, (labels, predictions), 1)
    per_class_recall = confusion.diagonal() / np.maximum(confusion.sum(1), 1)
    return {
        "loss": float(np.sum(losses) / len(labels)),
        "accuracy": float((predictions == labels).mean()),
        "balanced_accuracy": float(per_class_recall[confusion.sum(1) > 0].mean()),
        "confusion": confusion.tolist(),
    }


def train_classifier(cfg, device: str = "cuda") -> Dict:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    os.makedirs(CLASSIFIER_DIR, exist_ok=True)
    train_x, train_y, _ = _load_split(cfg, "train")
    val_x, val_y, _ = _load_split(cfg, "val")
    test_x, test_y, _ = _load_split(cfg, "test")
    print(f"Input grid: {train_x.shape[1:]}, train class counts: {np.bincount(train_y, minlength=len(ANATOMY_CLASSES))}")

    model = AnatomyClassifier().to(device)
    class_counts = np.bincount(train_y, minlength=len(ANATOMY_CLASSES))
    class_weights = torch.tensor(len(train_y) / (len(ANATOMY_CLASSES) * class_counts), dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_key, history = None, []
    for epoch in range(EPOCHS):
        model.train()
        order = np.random.permutation(len(train_x))
        train_loss = 0.0
        for start in tqdm(range(0, len(order), BATCH_SIZE), desc=f"Epoch {epoch + 1}/{EPOCHS}", unit="batch", leave=False):
            idx = order[start:start + BATCH_SIZE]
            x = torch.from_numpy(train_x[idx, None]).to(device=device, dtype=torch.float32)
            y = torch.from_numpy(train_y[idx]).to(device)
            x = _random_shift(x, MAX_SHIFT)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(model(x).float(), y, weight=class_weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(idx)
        scheduler.step()

        val = _evaluate(model, val_x, val_y, device)
        history.append({"epoch": epoch + 1, "train_loss": train_loss / len(train_x), **{f"val_{k}": v for k, v in val.items() if k != "confusion"}})
        print(
            f"Epoch {epoch + 1}: train loss {train_loss / len(train_x):.4f} | val loss {val['loss']:.4f} | "
            f"val acc {val['accuracy']:.4f} | val balanced acc {val['balanced_accuracy']:.4f}"
        )
        key = (val["balanced_accuracy"], -val["loss"])
        if best_key is None or key > best_key:
            best_key = key
            torch.save({"model": model.state_dict(), "epoch": epoch + 1, "classes": ANATOMY_CLASSES}, CLASSIFIER_CKPT)

    model = load_classifier(CLASSIFIER_CKPT, device=device)
    report = {
        "classes": ANATOMY_CLASSES,
        "best_epoch": torch.load(CLASSIFIER_CKPT, map_location="cpu")["epoch"],
        "val": _evaluate(model, val_x, val_y, device),
        "test": _evaluate(model, test_x, test_y, device),
        "history": history,
    }
    with open(os.path.join(CLASSIFIER_DIR, "training_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(f"Best epoch {report['best_epoch']} | test acc {report['test']['accuracy']:.4f} | "
          f"test balanced acc {report['test']['balanced_accuracy']:.4f}")
    print(f"Test confusion (rows=true {ANATOMY_CLASSES}):\n{np.asarray(report['test']['confusion'])}")
    return report


if __name__ == "__main__":
    from environment_setup import load_config

    train_classifier(load_config())
