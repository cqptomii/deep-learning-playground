import json
import os

import pandas as pd
import torch


class History:

    def __init__(self):
        self.batch_records = []
        self.epoch_records = []
        self.epoch_durations = {}
        self.training_duration_seconds = None

    def log_batch(
        self,
        epoch: int,
        step: int,
        stage: str,
        metrics: dict,
        **kwargs
    ):
        self.batch_records.append({
            "epoch": epoch,
            "step": step,
            "stage": stage,
            **metrics,
            **kwargs
        })

    def log_epoch(
        self,
        epoch: int,
        stage: str,
        metrics: dict,
        **kwargs
    ):
        self.epoch_records.append({
            "epoch": epoch,
            "stage": stage,
            **metrics,
            **kwargs
        })

    def batch_dataframe(self):
        return pd.DataFrame(self.batch_records)

    def epoch_dataframe(self):
        return pd.DataFrame(self.epoch_records)

    def save_csv(self, directory: str, filename: str = "metrics.csv") -> str:
        """Write one row per epoch, plus the test row, as numeric CSV cells.

        Validation metrics logged separately are merged into the epoch row.
        A scalar tensor becomes a float. A matrix or a vector is stored as JSON.
        Epoch timings are in seconds; the final epoch also contains total fit time.

        Args:
            directory: Folder that receives the file. It is created when missing.
            filename: Name of the CSV file.

        Returns:
            str: Path of the written file.
        """
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, filename)
        frame = pd.DataFrame(self._csv_rows())
        if not frame.empty:
            leading = [
                column for column in ("epoch", "stage") if column in frame.columns
            ]
            others = [column for column in frame.columns if column not in leading]
            frame = frame[leading + others]
        frame.to_csv(path, index=False)
        return path

    def _csv_rows(self) -> list[dict]:
        merged: dict[tuple, dict] = {}
        order: list[tuple] = []
        for record in self.epoch_records:
            stage = record.get("stage")
            epoch = record.get("epoch")
            key = ("test", epoch) if stage == "test" else ("epoch", epoch)
            if key not in merged:
                order.append(key)
                merged[key] = {
                    "epoch": epoch,
                    "stage": "test" if stage == "test" else "train",
                }
            row = merged[key]
            for name, value in record.items():
                if name in ("epoch", "stage"):
                    continue
                row[name] = _csv_value(value)
        
        for epoch, durations in self.epoch_durations.items():
            key = ("epoch", epoch)
            if key not in merged:
                order.append(key)
                merged[key] = {"epoch": epoch, "stage": "train"}
            merged[key].update(durations)
        
        if self.training_duration_seconds is not None and self.epoch_durations:
            last_epoch = next(reversed(self.epoch_durations))
            merged[("epoch", last_epoch)]["training_total_seconds"] = self.training_duration_seconds
        return [merged[key] for key in order]


def _csv_value(value):
    """Convert a metric value into a CSV cell."""
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu()
        if value.numel() == 1:
            return float(value.item())
        return json.dumps(value.tolist())

    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value)

    if hasattr(value, "tolist") and not isinstance(value, (str, bytes)):
        converted = value.tolist()
        if isinstance(converted, (int, float)):
            return converted
        return json.dumps(converted)

    return value
