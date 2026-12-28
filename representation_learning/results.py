"""Result files of representation_learning: one JSON per task and method with the metrics of every seed and their summary over the seeds."""
import json
import os

import numpy as np


def summarize_over_seeds(per_seed):
    """{metric: {"mean", "std"}} over the seeds of every "<metric>_mean" of the per-seed summaries (std: population)."""
    metrics = [key[: -len("_mean")] for key in per_seed[0]["summary"] if key.endswith("_mean")]
    summary = {}
    for metric in metrics:
        values = np.array([seed_result["summary"][f"{metric}_mean"] for seed_result in per_seed], dtype=np.float64)
        summary[metric] = {"mean": float(values.mean()), "std": float(values.std())}
    return summary


def select_per_seed(task, per_config):
    """
    Per-seed results of a regularisation sweep: for every (seed, outer fold) the row of the config with the lowest
    inner_val_score (the inner-val selection score of the selected epoch, lower is better; strict <, so a tie keeps the
    earlier config of the grid). per_config: [{"dropout", "weight_decay", "per_seed"}] in grid order, per_seed as returned by
    methods/training.py run_seeds. Returns [{"seed", "per_fold", "summary", "seconds"}] whose per_fold rows carry the dropout and
    the weight decay of their selected config; seconds is the sum over the configs.
    """
    selected = []
    for seed_position, first in enumerate(per_config[0]["per_seed"]):
        per_fold = []
        for fold_position in range(len(first["per_fold"])):
            best = per_config[0]
            for config in per_config[1:]:
                row = config["per_seed"][seed_position]["per_fold"][fold_position]
                best_row = best["per_seed"][seed_position]["per_fold"][fold_position]
                if row["inner_val_score"] < best_row["inner_val_score"]:
                    best = config
            row = best["per_seed"][seed_position]["per_fold"][fold_position]
            per_fold.append({**row, "dropout": best["dropout"], "weight_decay": best["weight_decay"]})
        selected.append(
            {
                "seed": first["seed"],
                "per_fold": per_fold,
                "summary": task.summarize_fold_metrics(per_fold),
                "seconds": sum(config["per_seed"][seed_position]["seconds"] for config in per_config),
            }
        )
    return selected


def write_json_atomically(result, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary_path = f"{path}.tmp"
    with open(temporary_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    os.replace(temporary_path, path)


def as_json_value(value):
    """The value as it reads back from a JSON file (tuples become lists)."""
    return json.loads(json.dumps(value))


def check_existing_result(path, settings):
    """Raises if the result at `path` was produced with other settings than `settings`; the result is then up to date."""
    with open(path, "r", encoding="utf-8") as f:
        existing = json.load(f)
    differing = [key for key, value in settings.items() if existing.get("settings", {}).get(key) != value]
    if differing:
        raise ValueError(f"{path} was produced with other {differing} than the current config; delete it to rerun.")


def load_result(path):
    """The result JSON at path, or None if there is none."""
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
