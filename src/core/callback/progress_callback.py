from __future__ import annotations

from typing import TYPE_CHECKING

from tqdm.auto import tqdm

from .base_callback import BaseCallback

if TYPE_CHECKING:
    from ..engine import Trainer


class ProgressCallback(BaseCallback):

    def __init__(self):
        self.epoch_bar = None
        self.batch_bar = None

    def on_train_begin(self, trainer : Trainer):
        self.epoch_bar = tqdm(
            total=trainer.epochs,
            desc="Training",
            unit="epoch",
            position=0,
        )

    def on_epoch_begin(self, trainer : Trainer, epoch : int):
        self.batch_bar = tqdm(
            total=len(trainer.train_loader),
            desc=f"Epoch {epoch}/{trainer.epochs}",
            unit="batch",
            position=1,
            leave=False,
        )

    def on_train_batch_end(self, trainer : Trainer, batch_idx : int, metrics : dict | None = None):
        """Advance the batch bar.

        Args:
            trainer (Trainer): The trainer running the epoch.
            batch_idx (int): Index of the batch that just finished.
            metrics (dict | None): Batch metrics. The trainer does not always provide them.
        """
        if self.batch_bar is None:
            return
        self.batch_bar.update(1)
        self.batch_bar.set_postfix(self._postfix(metrics or {}))

    def on_validation_end(self, trainer : Trainer, metrics : dict):
        if self.epoch_bar is not None:
            self.epoch_bar.set_postfix(self._postfix(metrics))

    def on_epoch_end(self, trainer : Trainer, epoch : int, metrics : dict):
        if self.epoch_bar is not None:
            self.epoch_bar.update(1)
            self.epoch_bar.set_postfix(self._postfix(metrics))

        if self.batch_bar is not None:
            self.batch_bar.close()
            self.batch_bar = None

    def on_train_end(self, trainer : Trainer):
        if self.batch_bar is not None:
            self.batch_bar.close()
            self.batch_bar = None

        if self.epoch_bar is not None:
            self.epoch_bar.close()
            self.epoch_bar = None
    
    def on_test_end(self, trainer : Trainer, metrics : dict):
        if self.epoch_bar is not None:
            self.epoch_bar.set_postfix(self._postfix(metrics))

    def on_test_begin(self, trainer : Trainer):
        if self.epoch_bar is not None:
            self.epoch_bar.set_description("Testing")

    @staticmethod
    def _postfix(metrics: dict) -> dict:
        """Format the scalar metrics that can be shown in the progress bar.

        Args:
            metrics (dict): Metric names mapped to numbers or tensors.

        Returns:
            dict: Display names mapped to four-decimal strings.
        """
        postfix = {}
        for name, value in metrics.items():
            scalar = _as_float(value)
            if scalar is not None:
                postfix[name] = f"{scalar:.4f}"
        return postfix


def _as_float(value):
    """Return a Python float when the metric value is a single number.

    Args:
        value: Metric value stored by the trainer.

    Returns:
        float | None: The scalar value, or None when it cannot be displayed.
    """
    if value is None or isinstance(value, (list, tuple, dict)):
        return None
    if hasattr(value, "detach"):
        value = value.detach()
        if value.numel() != 1:
            return None
        return float(value.item())
    if isinstance(value, (int, float)):
        return float(value)
    return None
