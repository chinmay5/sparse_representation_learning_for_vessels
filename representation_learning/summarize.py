"""Summarize the INSTED, TopCoW and TopAneu results from the saved result JSONs, without training or inference.
Writes the main table (results_table.md / .tex, results_summary.csv) and the transformer ablation table
(transformer_ablation_table.md / .tex, transformer_ablation_summary.csv) to summary_dir(), and the Voreen graph extraction
summary to analysis_dir() when the per-case Betti CSVs of graphs/analyze_extraction.py exist:
    python -m representation_learning.summarize
Values are percentages, mean ± population standard deviation over the seeds of the mean over the 3 outer folds; bold marks the
best method in each column. The generic helpers are in summary_tables.py.
"""
import os

from representation_learning.datasets.insted import TASK_NAME as INSTED_TASK_NAME
from representation_learning.datasets.topaneu import TASK_NAME as TOPANEU_TASK_NAME
from representation_learning.datasets.topcow import TASK_NAME as TOPCOW_TASK_NAME
from representation_learning.graphs.analyze_extraction import extraction_analysis_dir, write_summary
from representation_learning.methods.registry import (
    DEFAULT_SPARSE_VAE_FEATURES,
    METHOD_NAMES,
    NO_TRANSFORMER_SPARSE_VAE_FEATURES,
    result_name,
)
from representation_learning.paths import summary_dir
from representation_learning.summary_tables import collect_rows, latex_table, markdown_table, write_csv, write_reports, write_text

MULTICLASS_METRICS = (("balanced_accuracy", "BAcc"), ("f1_macro", "Macro F1"))
BINARY_METRICS = MULTICLASS_METRICS + (("roc_auc", "AUROC"),)  # the two-class tasks also report the area under the ROC curve
# (task name, display name, (metric key, column name)); the metric keys are those of the result JSON "summary". A result
# without a metric (e.g. AUROC of a result saved before it was computed) shows as missing.
TASKS = (
    (INSTED_TASK_NAME, "INSTED", MULTICLASS_METRICS),
    (TOPCOW_TASK_NAME, "TopCoW", BINARY_METRICS),
    (TOPANEU_TASK_NAME, "TopAneu", BINARY_METRICS),
)


def method_group(group, methods):
    """(group name, [(result name, display name)]) of methods of the default sparse VAE."""
    return group, [(result_name(method, DEFAULT_SPARSE_VAE_FEATURES), METHOD_NAMES[method]) for method in methods]


METHOD_GROUPS = (
    method_group("Frozen features + probe", ("dense_rf", "dense_cnn", "sparse_vae_rf", "sparse_vae_readout", "sparse_vae_readout_trainable_proj")),
    method_group("Supervised end-to-end", ("resnet3d", "vit3d")),
    method_group("Voreen graph", ("gin", "gcn", "sage", "gatv2")),
)


# Transformer ablation: the sparse VAE with and without transformer blocks through the RF probe and the two readouts.
TRANSFORMER_ABLATION_GROUPS = tuple(
    (
        group,
        [
            (result_name(method, DEFAULT_SPARSE_VAE_FEATURES), "With transformer"),
            (result_name(method, NO_TRANSFORMER_SPARSE_VAE_FEATURES), "Without transformer"),
        ],
    )
    for group, method in (
        ("SparseVAE + RF", "sparse_vae_rf"),
        ("SparseVAE + Readout", "sparse_vae_readout"),
        ("SparseVAE + Readout + FT", "sparse_vae_readout_trainable_proj"),
    )
)


def write_transformer_ablation(out_dir):
    """transformer_ablation_table.md / .tex and transformer_ablation_summary.csv of the saved ablation results."""
    rows = collect_rows(TRANSFORMER_ABLATION_GROUPS, TASKS)
    description = (
        "# Transformer ablation\n\n"
        "Our sparse VAE with and without transformer blocks (same loss, `model.type=sparse_vae_384` / "
        "`sparse_vae_no_transformer_384`), through the RF probe, the readout on the frozen features and the readout with a "
        "trainable projection (Readout + FT).\n\n"
        "Values are percentages, mean ± population standard deviation over the seeds of the mean over the 3 outer folds. "
        "Bold marks the best row in each column.\n\n"
    )
    os.makedirs(out_dir, exist_ok=True)
    write_text(description + markdown_table(rows, TASKS), os.path.join(out_dir, "transformer_ablation_table.md"))
    write_text(latex_table(rows, TASKS), os.path.join(out_dir, "transformer_ablation_table.tex"))
    write_csv(rows, os.path.join(out_dir, "transformer_ablation_summary.csv"), TASKS)


def main(out_dir):
    rows = write_reports(METHOD_GROUPS, TASKS, out_dir)
    print(markdown_table(rows, TASKS))
    write_transformer_ablation(out_dir)
    if os.path.isdir(extraction_analysis_dir()):
        write_summary()


if __name__ == "__main__":
    main(summary_dir())
