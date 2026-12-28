"""Generic table, CSV and LaTeX helpers used by summarize.py and ablations/transformer_ablation.py.
   collect_rows : Is used for collecting the saved result summaries.
   markdown_table : Is used for formatting comparison tables in Markdown.
   latex_table : Is used for formatting the comparison in LaTeX.
   write_csv : Is used for exporting numeric comparison results.
Every function that depends on the tasks takes them as `tasks`, a tuple of
(task name, display name, ((metric key, column name), ...)); the metric keys are those of the result JSON "summary".
Rows are (group, result name, display name); tasks or methods without results show as missing.
"""
import csv
import os

import numpy as np

from representation_learning.paths import results_path
from representation_learning.results import load_result

MISSING = "–"


def metric_stats(task, result_name, metrics):
    """{metric key: (mean, std, seed count)} of the result JSON; metrics it lacks (or a missing JSON) are absent."""
    result = load_result(results_path(task, result_name))
    if result is None:
        return {}
    if result["settings"]["max_folds"] is not None:
        raise ValueError(
            f"{results_path(task, result_name)} is a smoke-test result (max_folds={result['settings']['max_folds']}); "
            "delete it before tabulating."
        )
    return {
        key: (result["summary"][key]["mean"], result["summary"][key]["std"], len(result["per_seed"]))
        for key, _ in metrics
        if key in result["summary"]
    }


def collect_rows(groups, tasks):
    """[(group, result name, display name, {(task, metric): (mean, std, seeds)})]."""
    rows = []
    for group, methods in groups:
        for result_name, name in methods:
            stats = {}
            for task, _, metrics in tasks:
                stats.update({(task, key): value for key, value in metric_stats(task, result_name, metrics).items()})
            rows.append((group, result_name, name, stats))
    return rows


def columns(tasks):
    """[(task, display name, metric key, column name)] in table order."""
    return [(task, task_name, key, column) for task, task_name, metrics in tasks for key, column in metrics]


def best_means(rows):
    """{(task, metric): best mean in percent (one decimal)} over all methods."""
    best = {}
    for _, _, _, stats in rows:
        for column, (mean, _, _) in stats.items():
            best[column] = max(best.get(column, -np.inf), round(100 * mean, 1))
    return best


def cell(stats, column, best, plus_minus, bold):
    if column not in stats:
        return None
    mean, std, _ = stats[column]
    text = f"{100 * mean:.1f}{plus_minus}{100 * std:.1f}"
    is_best = round(100 * mean, 1) == best.get(column)
    return bold(text) if is_best else text


def bold_markdown(text):
    return f"**{text}**"


def bold_latex(text):
    return f"\\textbf{{{text}}}"


def markdown_table(rows, tasks):
    cols = columns(tasks)
    best = best_means(rows)
    header = ["Method"] + [f"{task_name} {column}" for _, task_name, _, column in cols]
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|"]
    current_group = None
    for group, _, name, stats in rows:
        if group != current_group:
            lines.append("| " + " | ".join([f"*{group}*"] + [""] * (len(header) - 1)) + " |")
            current_group = group
        values = [cell(stats, (task, key), best, " ± ", bold_markdown) for task, _, key, _ in cols]
        lines.append("| " + " | ".join([name] + [v if v is not None else MISSING for v in values]) + " |")
    return "\n".join(lines) + "\n"


def latex_escape(text):
    for char in ("&", "%", "_", "#"):
        text = text.replace(char, f"\\{char}")
    return text


def latex_table(rows, tasks, caption_note=""):
    cols = columns(tasks)
    best = best_means(rows)
    num_cols = 1 + len(cols)
    lines = [
        f"% Outer-test results, mean $\\pm$ std over the seeds of the mean over the 3 outer folds (%{caption_note});"
        " best mean per column in bold.",
        "\\begin{tabular}{l " + " ".join("c" * len(metrics) for _, _, metrics in tasks) + "}",
        "\\toprule",
    ]
    spans, cmidrules, start = [], [], 2
    for _, task_name, metrics in tasks:
        spans.append(f"\\multicolumn{{{len(metrics)}}}{{c}}{{{task_name}}}")
        cmidrules.append(f"\\cmidrule(lr){{{start}-{start + len(metrics) - 1}}}")
        start += len(metrics)
    lines.append(" & " + " & ".join(spans) + " \\\\")
    lines.append(" ".join(cmidrules))
    lines.append("Method & " + " & ".join(column for _, _, _, column in cols) + " \\\\")
    current_group = None
    for group, _, name, stats in rows:
        if group != current_group:
            lines.append("\\midrule")
            lines.append(f"\\multicolumn{{{num_cols}}}{{l}}{{\\textit{{{latex_escape(group)}}}}} \\\\")
            current_group = group
        values = [cell(stats, (task, key), best, "\\,$\\pm$\\,", bold_latex) for task, _, key, _ in cols]
        lines.append(" & ".join([latex_escape(name)] + [v if v is not None else "--" for v in values]) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def write_csv(rows, path, tasks):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["task", "group", "result", "name", "metric", "mean", "std", "n_seeds"])
        for group, result_name, name, stats in rows:
            for task, _, key, _ in columns(tasks):
                if (task, key) not in stats:
                    continue
                mean, std, n_seeds = stats[(task, key)]
                writer.writerow([task, group, result_name, name, key, mean, std, n_seeds])


def write_text(text, path):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"Saved: {path}")


def write_reports(groups, tasks, out_dir, caption_note=""):
    """Write results_table.md / .tex and results_summary.csv of tasks to out_dir; returns the rows."""
    os.makedirs(out_dir, exist_ok=True)
    rows = collect_rows(groups, tasks)
    write_text(markdown_table(rows, tasks), os.path.join(out_dir, "results_table.md"))
    write_text(latex_table(rows, tasks, caption_note), os.path.join(out_dir, "results_table.tex"))
    write_csv(rows, os.path.join(out_dir, "results_summary.csv"), tasks)
    print(f"Saved: {os.path.join(out_dir, 'results_summary.csv')}")
    return rows
