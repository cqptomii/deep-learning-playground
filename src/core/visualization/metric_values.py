from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch


def scalar_value(value: Any) -> float | None:
    """Return a finite float for a scalar metric, or ``None`` when it cannot be drawn.

    One-element tensors and numpy values are converted. A vector is reduced
    to its mean so a per-class metric still produces one curve.
    """
    if value is None or isinstance(value, bool):
        return None

    if isinstance(value, (int, float)):
        number = float(value)
        if number != number or number in (float("inf"), float("-inf")):
            return None
        return number

    if isinstance(value, torch.Tensor):
        value = value.detach().cpu()

    array = np.asarray(value, dtype=float).reshape(-1)
    if array.size == 0:
        return None
    number = float(array.mean())
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def macro_f1(matrix: Any) -> float | None:
    """Return the macro F1 score of a square confusion matrix."""
    if isinstance(matrix, torch.Tensor):
        matrix = matrix.detach().cpu()
    array = np.asarray(matrix, dtype=float)
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[0] != array.shape[1]:
        return None

    true_positive = np.diag(array)
    false_positive = array.sum(axis=0) - true_positive
    false_negative = array.sum(axis=1) - true_positive
    denominator = 2 * true_positive + false_positive + false_negative
    valid = denominator > 0
    if not np.any(valid):
        return 0.0
    return float(((2 * true_positive[valid]) / denominator[valid]).mean())


def lookup_metric(metrics: dict, name: str, stage: str) -> Any:
    """Read a metric, preferring the key that matches the visualizer stage.

    Training stores ``train_``, validation stores ``val_`` and test stores
    ``test_``. The plain name is accepted as well.
    """
    prefix = {"train": "train", "validation": "val", "test": "test"}.get(stage)
    keys = []
    if prefix is not None:
        keys.append(f"{prefix}_{name}")
    keys.append(name)
    for extra in ("val", "test", "train"):
        if extra != prefix:
            keys.append(f"{extra}_{name}")

    for key in keys:
        value = metrics.get(key)
        if value is not None:
            return value
    return None


def show_figure(figure) -> None:
    """Open an interactive window when a GUI backend is available."""
    if plt.get_backend().lower() == "agg":
        return
    try:
        figure.canvas.draw()
        plt.show(block=False)
        figure.canvas.flush_events()
    except Exception:
        return
