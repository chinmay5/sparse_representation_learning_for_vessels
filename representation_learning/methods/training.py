"""
Fold-wise training with inner-validation epoch selection, shared by every torch method (3D conv head on frozen dense latents, MONAI
ResNet / ViT, graph / token networks).

A TrainingSetup holds everything a method needs besides the task (dataset, model, optimiser settings, loaders, forward
function). Per outer fold and seed, run_fold trains the model on the inner-train split of outer-train for all num_epochs
epochs (no early stopping), keeps the epoch that is best on the inner-val split (task.selection_score), and evaluates that
model once on the outer-test split (fold["val_idx"]); there is no refit. The inner split is drawn with inner_split_seed
(task.make_inner_split_indices), so it is the same for every seed; the seed sets the model initialisation and the
shuffle order only. The task object (MulticlassTask / LossSelectedMulticlassTask / PatientGroupedMulticlassTask) supplies all
task-specific parts.
Every training run is seeded and runs with deterministic GPU kernels (enable_deterministic_execution), so repeating a run on the
same GPU type, folds and settings reproduces it bit for bit (except for the MONAI ResNet, whose 3D max-pool backward has no
deterministic CUDA kernel).
"""
import copy
import os
import random
import time
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from representation_learning.methods.models import forward_logits

# Read by cuBLAS when its handle is created, i.e. at the first CUDA matmul of the process: set at import so that it
# precedes any CUDA use; torch.use_deterministic_algorithms(True) needs it for deterministic cuBLAS kernels.
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def enable_deterministic_execution(allow_tf32, warn_only=False):
    """
    Deterministic cuDNN / CUDA kernels, with TensorFloat-32 matmuls and convolutions allowed or not (allow_tf32). An op without
    a deterministic implementation raises, unless warn_only: then it warns and runs its nondeterministic kernel. Only the MONAI
    ResNet needs warn_only (the backward of its 3D max-pool has no deterministic CUDA kernel); with warn_only PyTorch may also
    select nondeterministic kernels of other ops (e.g. the memory-efficient attention backward), so every other method runs strict.
    """
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    torch.backends.cudnn.allow_tf32 = allow_tf32
    torch.use_deterministic_algorithms(True, warn_only=warn_only)


def seed_worker(worker_id: int):
    """DataLoader worker_init_fn: numpy / random of each worker follow the worker's torch seed (loader seed + worker id)."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def count_trainable_params(model):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def make_loader_kwargs(batch_size, num_workers, collate_fn=None, shuffle=False, drop_last=False, seed=None):
    """DataLoader keyword arguments; a shuffling loader needs seed (the seed of its own shuffling generator)."""
    kwargs = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "drop_last": drop_last,
        "num_workers": num_workers,
        "pin_memory": False,
    }
    if collate_fn is not None:
        kwargs["collate_fn"] = collate_fn
    if shuffle:
        if seed is None:
            raise ValueError("A shuffling loader needs a seed.")
        kwargs["generator"] = torch.Generator().manual_seed(seed)
    if num_workers > 0:
        kwargs["worker_init_fn"] = seed_worker
        kwargs["prefetch_factor"] = 2
        # Persistent workers leak ~16 file descriptors per discarded loader (every fit builds fresh loaders, exhausting the
        # open-file limit) when pin_memory is on, so pinning is off.
        kwargs["persistent_workers"] = True
    return kwargs


def forward_features(model, batch, device):
    return forward_logits(model, batch["features"].to(device=device, dtype=torch.float32))


def forward_dense_grid(model, batch, device):
    """MONAI forward under bf16 autocast on CUDA; logits cast to float32 for the loss / prediction (no GradScaler)."""
    inputs = batch["dense_grid"].to(device=device, dtype=torch.float32)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits = forward_logits(model, inputs)
    return logits.float()


def forward_graph(model, batch, device):
    """Forward of a graph / token network on a torch_geometric Batch."""
    return model(batch.to(device))


def train_step(model, batch, optimizer, criterion, device, task, forward_fn, label_key):
    target = task.targets_to_device(batch[label_key], device)

    optimizer.zero_grad(set_to_none=True)
    logits = forward_fn(model, batch, device)
    loss = criterion(logits, target)
    loss.backward()
    optimizer.step()

    return float(loss.item()), int(logits.shape[0])


def evaluate(model, loader, criterion, device, task, forward_fn, label_key):
    model.eval()
    total_loss = 0.0
    y_true, y_pred, y_scores = [], [], []
    with torch.no_grad():
        for batch in loader:
            targets = task.targets_to_device(batch[label_key], device)
            logits = forward_fn(model, batch, device)
            loss = criterion(logits, targets)
            total_loss += float(loss.item()) * int(logits.shape[0])
            y_true.append(targets.cpu().numpy().astype(np.int64))
            y_pred.append(task.predict(logits).cpu().numpy())
            y_scores.append(task.class_scores(logits).float().cpu().numpy())
    y_true = np.concatenate(y_true, axis=0)
    y_pred = np.concatenate(y_pred, axis=0)
    y_scores = np.concatenate(y_scores, axis=0)
    metrics = task.compute_metrics(y_true, y_pred, y_scores)
    metrics["loss"] = float(total_loss / max(1, len(loader.dataset)))
    return metrics


def train_one_fold_with_inner_val_selection(
    *,
    task,
    model,
    optimizer,
    criterion,
    train_loader,
    val_loader,
    device,
    num_epochs: int,
    forward_fn,
    label_key: str,
    pbar_desc: str,
):
    """Returns (state dict of the epoch that is best on inner-val, that epoch, its inner-val selection score); all num_epochs epochs are trained."""
    best_state = None
    best_score = task.initial_best_score
    best_epoch = -1

    epoch_pbar = tqdm(range(1, num_epochs + 1), desc=pbar_desc, leave=False)
    for epoch in epoch_pbar:
        model.train()
        train_loss_sum = 0.0
        train_count = 0

        for batch in train_loader:
            loss, batch_n = train_step(model, batch, optimizer, criterion, device, task, forward_fn, label_key)
            train_loss_sum += float(loss) * int(batch_n)
            train_count += int(batch_n)

        val_metrics = evaluate(model, val_loader, criterion, device, task, forward_fn, label_key)
        train_loss = float(train_loss_sum / max(1, train_count))
        epoch_pbar.set_postfix(
            {
                "train_loss": f"{train_loss:.4f}",
                "inner_val_loss": f"{val_metrics['loss']:.4f}",
                **task.progress_postfix(val_metrics),
            }
        )

        score = task.selection_score(val_metrics)
        if task.is_improvement(score, best_score):
            best_score = score
            best_epoch = int(epoch)
            best_state = copy.deepcopy(model.state_dict())

    if best_state is None:
        raise RuntimeError(f"{pbar_desc}: no valid model state.")
    return best_state, best_epoch, best_score


@dataclass
class TrainingSetup:
    """
    What one torch method trains on.
    dataset: indexed by case index, items (or Data) carry the targets under label_key.
    build_model: zero-argument callable returning a fresh model.
    """

    dataset: object
    build_model: Callable
    forward_fn: Callable
    label_key: str
    lr: float
    weight_decay: float
    batch_size: int
    num_workers: int
    collate_fn: Optional[Callable] = None
    loader_cls: Callable = DataLoader
    drop_last_train: bool = False  # the inner-train loader drops its last incomplete batch (evaluation loaders never do)


def run_fold(setup, task, labels, fold, seed, num_epochs, inner_val_fraction, inner_split_seed, device, desc):
    """Outer-test metrics of one outer fold (module docstring), with the fold, best epoch, inner-val score and sizes."""
    outer_train_idx = np.asarray(fold["train_idx"], dtype=np.int64)
    outer_test_idx = np.asarray(fold["val_idx"], dtype=np.int64)
    inner_train_idx, inner_val_idx = task.make_inner_split_indices(
        outer_train_idx=outer_train_idx,
        outer_train_labels=labels[outer_train_idx],
        inner_val_fraction=inner_val_fraction,
        random_state=inner_split_seed,
    )

    set_seed(seed)  # model initialisation and batch order
    loader_cls = setup.loader_cls
    train_loader = loader_cls(
        Subset(setup.dataset, inner_train_idx.tolist()),
        **make_loader_kwargs(
            setup.batch_size, setup.num_workers, setup.collate_fn, shuffle=True, drop_last=setup.drop_last_train, seed=seed
        ),
    )
    val_loader = loader_cls(
        Subset(setup.dataset, inner_val_idx.tolist()),
        **make_loader_kwargs(setup.batch_size, setup.num_workers, setup.collate_fn),
    )
    model = setup.build_model().to(device)
    optimizer = AdamW(model.parameters(), lr=setup.lr, weight_decay=setup.weight_decay)
    # Class weights come from inner-train only.
    criterion = task.make_train_criterion(labels[inner_train_idx], device)
    best_state, best_epoch, best_score = train_one_fold_with_inner_val_selection(
        task=task,
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        num_epochs=num_epochs,
        forward_fn=setup.forward_fn,
        label_key=setup.label_key,
        pbar_desc=desc,
    )
    model.load_state_dict(best_state)

    test_loader = loader_cls(
        Subset(setup.dataset, outer_test_idx.tolist()),
        **make_loader_kwargs(setup.batch_size, setup.num_workers, setup.collate_fn),
    )
    metrics = evaluate(model, test_loader, task.make_eval_criterion(), device, task, setup.forward_fn, setup.label_key)
    metrics.update(
        fold=int(fold["fold"]),
        best_epoch=int(best_epoch),
        inner_val_score=float(best_score),
        n_inner_train=len(inner_train_idx),
        n_inner_val=len(inner_val_idx),
        n_test=len(outer_test_idx),
        num_trainable_params=count_trainable_params(model),
    )
    return metrics


def run_seeds(setup, task, labels, folds, seeds, num_epochs, inner_val_fraction, inner_split_seed, device, name):
    """
    [{"seed", "per_fold", "summary", "seconds"}] of the seeds: per seed the run_fold metrics of every outer fold and their
    mean / std over the folds. labels: per-case targets aligned with setup.dataset (class weights and inner splits).
    """
    labels = np.asarray(labels, dtype=np.int64)
    per_seed = []
    for seed in seeds:
        seed_start = time.time()
        per_fold = []
        for fold in folds:
            desc = f"{name} seed {seed} fold {fold['fold']}"
            metrics = run_fold(
                setup, task, labels, fold, seed, num_epochs, inner_val_fraction, inner_split_seed, device, desc
            )
            print(f"{desc}: best epoch {metrics['best_epoch']}, test {task.report_line(metrics)}", flush=True)
            per_fold.append(metrics)
        per_seed.append(
            {
                "seed": int(seed),
                "per_fold": per_fold,
                "summary": task.summarize_fold_metrics(per_fold),
                "seconds": time.time() - seed_start,
            }
        )
    return per_seed
