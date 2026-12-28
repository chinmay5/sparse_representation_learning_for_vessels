"""
TopAneu aneurysm-type task (saccular vs non-saccular): the cases with their saved patient-grouped outer 3 folds, and the settings of the methods
that are specific to it. Run through representation_learning.run (see README).

The cases and labels are those of representation_learning/datasets/topaneu.py saccular_cases, the patient ids those of
its patient_ids_from_file_list. Repeat scans of a patient share a fold
(outer folds), and the inner-val split and the RF selection CV are patient-grouped as well (PatientGroupedMulticlassTask). The
input has the size of TopCoW's (320^3), so the MONAI settings and the dense CNN lr are TopCoW's.
"""
import os

from representation_learning.datasets.topaneu import (
    FULLRES_VOL_SIZE,
    NUM_CLASSES,
    TASK_NAME,
    TopAneuDenseDataset,
    patient_ids_from_file_list,
    saccular_cases,
)
from representation_learning.experiments.common import CaseTable
from representation_learning.experiments import topcow
from representation_learning.methods.folds import get_or_create_folds
from representation_learning.methods.multiclass import PatientGroupedMulticlassTask
from representation_learning.paths import folds_path

RANDOM_STATE = 42  # seed of the outer folds
MASK_FOLDER = "topaneu_cropped"  # folder of the masks (cfg.data.topaneu_isotropic_cropped) and of their Voreen graphs
DENSE_INPUT_DATASET = TopAneuDenseDataset  # dense MAISI extraction input
MONAI_SETTINGS = topcow.MONAI_SETTINGS
DENSE_CNN_SETTINGS = {**topcow.DENSE_CNN_SETTINGS, "weight_decay": 1e-4, "dropout": 0.6}
SWEEP_METHODS = ()  # no regularisation sweep


def load_case_table(cfg):
    mask_paths, labels = saccular_cases(cfg)
    task = PatientGroupedMulticlassTask(NUM_CLASSES, patient_ids_from_file_list(mask_paths))
    return CaseTable(
        task_name=TASK_NAME,
        mask_paths=mask_paths,
        labels=labels,
        folds=get_or_create_folds(labels, mask_paths, RANDOM_STATE, folds_path(TASK_NAME), task),
        task=task,
        volume_size_xyz=FULLRES_VOL_SIZE,
        graph_dir=os.path.join(cfg.rep_learning.graph_root, MASK_FOLDER),
    )
