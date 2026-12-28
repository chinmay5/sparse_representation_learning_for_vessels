"""
Single-label K-way classification tasks: MulticlassTask (INSTED) with stratified folds (outer, inner holdout and the RF
probe's inner 3-fold CV), class-weighted cross-entropy, epoch selection by inner-val balanced accuracy, and the
random-forest probe (on the flattened latent grid) whose hyperparameters are selected by a stratified 3-fold CV on
outer-train; LossSelectedMulticlassTask (TopCoW) with the same but epoch selection by the inner-val loss;
PatientGroupedMulticlassTask (TopAneu) with the same as MulticlassTask but every split grouped by patient.
A task with two classes (TopCoW, TopAneu) also reports roc_auc, the area under the ROC curve of the class-1 score minus the
class-0 score (the logits of the torch methods, predict_proba of the random forest; both rank the cases as the class-1
probability does); it does not enter any selection.
"""
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from torch import nn

from representation_learning.methods.folds import (
    RF_INNER_FOLDS,
    RF_INNER_RANDOM_STATE,
    make_stratified_3fold_indices,
    make_stratified_grouped_kfold_indices,
    positions_within,
)

# Random-forest probe grid searched by run_linear_probe_crossval for every multiclass task: 3 x 2 x 3 x 4 = 72 configs.
RF_PARAM_GRID = {
    "clf__n_estimators": [100, 200, 400],
    "clf__max_depth": [16, 32],
    "clf__min_samples_leaf": [1, 2, 4],
    "clf__max_leaf_nodes": [None, 100, 200, 500],
}


class MulticlassTask:
    initial_best_score = -1.0
    summary_keys = ("accuracy", "balanced_accuracy", "precision_macro", "recall_macro", "f1_macro")  # mean / std over the folds

    def __init__(self, num_classes: int):
        self.num_outputs = int(num_classes)
        self.labels = tuple(range(self.num_outputs))
        if self.num_outputs == 2:
            self.summary_keys = self.summary_keys + ("roc_auc",)

    def make_folds(self, labels, random_state):
        return make_stratified_3fold_indices(labels, random_state=random_state)

    def make_inner_split_indices(self, outer_train_idx, outer_train_labels, inner_val_fraction, random_state):
        sss = StratifiedShuffleSplit(n_splits=1, test_size=inner_val_fraction, random_state=random_state)
        inner_train_rel, inner_val_rel = next(sss.split(np.zeros_like(outer_train_labels), outer_train_labels))
        return outer_train_idx[inner_train_rel], outer_train_idx[inner_val_rel]

    def make_rf_selection_splits(self, outer_train_idx, outer_train_labels):
        """[(inner_train_idx, inner_val_idx)] the RF probe's grid search is scored on (stratified 3-fold CV)."""
        skf = StratifiedKFold(n_splits=RF_INNER_FOLDS, shuffle=True, random_state=RF_INNER_RANDOM_STATE)
        return [
            (outer_train_idx[train_rel], outer_train_idx[val_rel])
            for train_rel, val_rel in skf.split(np.zeros_like(outer_train_labels), outer_train_labels)
        ]

    def make_train_criterion(self, labels_np, device):
        class_counts = np.bincount(labels_np, minlength=self.num_outputs).astype(np.float32)
        class_weights = class_counts.sum() / np.maximum(class_counts, 1.0)
        class_weights = class_weights / class_weights.mean()
        return nn.CrossEntropyLoss(weight=torch.from_numpy(class_weights).to(device))

    def make_eval_criterion(self):
        return nn.CrossEntropyLoss()

    def targets_to_device(self, labels, device):
        return labels.to(device)

    def predict(self, logits):
        return torch.argmax(logits, dim=1)

    def class_scores(self, logits):
        """Per-class scores for roc_auc: the logits themselves (their softmax ranks the same but rounds to 1.0 in float32 once
        the logit gap exceeds ~17, which would tie confident cases)."""
        return logits

    def selection_score(self, val_metrics):
        return float(val_metrics["balanced_accuracy"])

    def is_improvement(self, score, best_score):
        return score > best_score

    def progress_postfix(self, val_metrics):
        return {"inner_val_bal_acc": f"{val_metrics['balanced_accuracy']:.4f}"}

    def report_line(self, metrics):
        line = f"BA {metrics['balanced_accuracy']:.4f} macro F1 {metrics['f1_macro']:.4f}"
        if "roc_auc" in metrics:
            line += f" AUROC {metrics['roc_auc']:.4f}"
        return line

    def compute_metrics(self, y_true, y_pred, class_scores):
        """
        Metrics of the predicted labels; class_scores: (samples, num_outputs) logits or class probabilities, only read for
        the roc_auc of two classes (scored by class_scores[:, 1] - class_scores[:, 0]).
        """
        metrics = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
            "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
            "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(self.labels)).tolist(),
        }
        if self.num_outputs == 2:
            metrics["roc_auc"] = float(roc_auc_score(y_true, class_scores[:, 1] - class_scores[:, 0]))
        return metrics

    def summarize_fold_metrics(self, per_fold):
        summary = {}
        for k in self.summary_keys:
            vals = np.array([fold[k] for fold in per_fold], dtype=np.float64)
            summary[f"{k}_mean"] = float(np.mean(vals))
            summary[f"{k}_std"] = float(np.std(vals))
        return summary

    def run_linear_probe_crossval(self, x, y, folds, random_state):
        """
          - Outer split = folds (train_idx/val_idx) -> val_idx treated as TEST for reporting.
          - Each random-forest config of RF_PARAM_GRID (x rows: the flattened latent grids) is scored by the
            mean balanced_accuracy over the splits of make_rf_selection_splits on outer-train (a 3-fold CV).
          - Refit the selected config on full outer-train, then evaluate once on outer-test.
        """
        per_fold = []
        all_true, all_pred, all_probabilities = [], [], []

        base_pipe = Pipeline(
            steps=[
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=400,
                        max_depth=None,
                        min_samples_split=2,
                        min_samples_leaf=1,
                        class_weight="balanced",
                        # Sequential: the grid search (worker processes) is the only parallel level. Any thread pool
                        # running sklearn's delayed functions (e.g. RF n_jobs=-1) races on the global warning filters
                        # they reset, which triggers sklearn's "`delayed` should be used with `Parallel`" UserWarning.
                        n_jobs=1,
                        random_state=random_state,
                    ),
                ),
            ]
        )

        for fold in folds:
            train_idx, test_idx = fold["train_idx"], fold["val_idx"]
            x_train, x_test = x[train_idx], x[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            # The selection splits as row positions in x_train.
            inner_splits = [
                (positions_within(inner_train_idx, train_idx), positions_within(inner_val_idx, train_idx))
                for inner_train_idx, inner_val_idx in self.make_rf_selection_splits(train_idx, y_train)
            ]
            search = GridSearchCV(
                estimator=base_pipe,
                param_grid=RF_PARAM_GRID,
                scoring="balanced_accuracy",
                cv=inner_splits,
                n_jobs=-1,
                refit=True,
                return_train_score=False,
            )
            search.fit(x_train, y_train)

            best_model = search.best_estimator_
            print(f"Fold {fold['fold']} | Best Params: {search.best_params_} | Best Inner-CV Balanced Accuracy: {search.best_score_:.4f}")
            y_pred = best_model.predict(x_test)
            y_probabilities = best_model.predict_proba(x_test)

            fold_metrics = self.compute_metrics(y_test, y_pred, y_probabilities)
            fold_metrics["fold"] = int(fold["fold"])
            fold_metrics["n_train"] = int(len(train_idx))
            fold_metrics["n_val"] = int(len(test_idx))
            fold_metrics["selected_params"] = {
                k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in search.best_params_.items()
            }
            fold_metrics["inner_cv_best_balanced_accuracy"] = float(search.best_score_)

            per_fold.append(fold_metrics)
            all_true.append(y_test)
            all_pred.append(y_pred)
            all_probabilities.append(y_probabilities)

        all_true = np.concatenate(all_true, axis=0)
        all_pred = np.concatenate(all_pred, axis=0)
        all_probabilities = np.concatenate(all_probabilities, axis=0)
        return {
            "per_fold": per_fold,
            "summary": self.summarize_fold_metrics(per_fold),
            "overall": self.compute_metrics(all_true, all_pred, all_probabilities),
        }


class LossSelectedMulticlassTask(MulticlassTask):
    """
    MulticlassTask whose epoch selection keeps the epoch with the lowest inner-val loss (ties keep the earlier epoch). The
    inner-val loss is the training criterion (class-weighted cross-entropy with the class weights of inner-train) evaluated
    on inner-val (methods/training.py evaluate); inner_val_score is that loss at the selected epoch.
    """

    initial_best_score = float("inf")

    def selection_score(self, val_metrics):
        return float(val_metrics["loss"])

    def is_improvement(self, score, best_score):
        return score < best_score


class PatientGroupedMulticlassTask(MulticlassTask):
    """
    MulticlassTask whose outer folds, inner holdout and RF selection CV keep all samples of a patient together (a shuffled
    StratifiedGroupKFold, class ratios kept per split). groups: patient id per sample, indexed like the labels.
    """

    def __init__(self, num_classes: int, groups):
        super().__init__(num_classes)
        self.groups = np.asarray(groups)

    def make_folds(self, labels, random_state):
        return make_stratified_grouped_kfold_indices(labels, self.groups, n_splits=3, random_state=random_state)

    def split_by_patient(self, outer_train_idx, outer_train_labels, n_splits, random_state):
        """Held-out folds of a shuffled StratifiedGroupKFold on outer-train: [(inner_train_idx, inner_val_idx)]."""
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        splits = []
        for inner_train_rel, inner_val_rel in splitter.split(
            np.zeros_like(outer_train_labels), outer_train_labels, self.groups[outer_train_idx]
        ):
            inner_train_idx, inner_val_idx = outer_train_idx[inner_train_rel], outer_train_idx[inner_val_rel]
            shared_patients = set(self.groups[inner_train_idx]) & set(self.groups[inner_val_idx])
            if shared_patients:
                raise RuntimeError(f"{len(shared_patients)} patients are in both the inner-train and the inner-val split.")
            splits.append((inner_train_idx, inner_val_idx))
        return splits

    def make_inner_split_indices(self, outer_train_idx, outer_train_labels, inner_val_fraction, random_state):
        """The first held-out fold of round(1 / inner_val_fraction) patient-grouped folds."""
        splits = self.split_by_patient(outer_train_idx, outer_train_labels, round(1.0 / inner_val_fraction), random_state)
        return splits[0]

    def make_rf_selection_splits(self, outer_train_idx, outer_train_labels):
        return self.split_by_patient(outer_train_idx, outer_train_labels, RF_INNER_FOLDS, RF_INNER_RANDOM_STATE)
