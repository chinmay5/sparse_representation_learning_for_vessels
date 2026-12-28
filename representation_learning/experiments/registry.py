"""The task modules of representation_learning and the loader of their case tables."""
from representation_learning.experiments import insted, topaneu, topcow

TASK_MODULES = {"insted": insted, "topcow": topcow, "topaneu_saccular": topaneu}
TASK_NAMES = tuple(TASK_MODULES)


def load_case_table(cfg, task):
    """CaseTable of the task (experiments/<task>.py) with the saved outer folds, created on the first use."""
    if task not in TASK_MODULES:
        raise ValueError(f"Unknown task {task}; expected one of {TASK_NAMES}")
    return TASK_MODULES[task].load_case_table(cfg)
