"""Post-hoc analysis helpers operating on stored run results."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix

from . import config


def per_class_acc(res: dict, y_test) -> dict:
    """Per-class test accuracy from the test predictions stored with a run."""
    preds, y = np.asarray(res["test_preds"]), np.asarray(y_test)
    return {c: float((preds[y == i] == i).mean()) for i, c in enumerate(config.CLASSES)}


def test_confusion(res: dict, y_test) -> np.ndarray:
    return confusion_matrix(np.asarray(y_test), np.asarray(res["test_preds"]), labels=range(10))


def summary_row(res: dict, label: str) -> dict:
    s = res["summary"]
    keys = ["params", "trainable_layers", "best_epoch", "train_acc", "val_acc", "test_acc",
            "train_loss", "val_loss", "test_loss", "gap_train_test", "gap_train_val",
            "min_val_loss", "min_val_loss_epoch", "final_epoch_train_loss", "final_epoch_val_loss"]
    return {"model": label, **{k: s[k] for k in keys}, "train_time_min": s["train_time_s"] / 60}
