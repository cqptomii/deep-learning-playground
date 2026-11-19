
from typing import List
from torch import nn

from ..metrics import BaseMetric
from .base_task import BaseTask


class SegmentationTask(BaseTask):

    def __init__(
        self,
        train_metrics: List[BaseMetric],
        test_metrics: List[BaseMetric],
        loss_fn=None
    ):
        if loss_fn is None:
            loss_fn = nn.CrossEntropyLoss()

        super().__init__(
            train_metrics,
            test_metrics,
            loss_fn
        )

    def to_device(self, batch, device):
        """Move images and segmentation masks to the specified device."""

        inputs, masks = batch

        return inputs.to(device), masks.to(device)

    def forward(self, model, batch):
        """Perform a forward pass through the segmentation model."""

        inputs, _ = batch

        outputs = model(inputs)

        # Handle torchvision segmentation models
        if isinstance(outputs, dict):
            outputs = outputs["out"]

        return outputs

    def compute_loss(self, outputs, batch):
        """Compute the segmentation loss."""

        _, masks = batch

        return self.loss_fn(outputs, masks)

    def get_batch_size(self, batch):
        return batch[0].size(0)
