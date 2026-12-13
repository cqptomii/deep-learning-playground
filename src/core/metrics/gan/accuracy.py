import torch

from ..base_metric import BaseMetric


class GANAccuracy(BaseMetric):
    """Accuracy of real/fake predictions made by the discriminator."""

    def __init__(self, model_index: int | None = None):
        if model_index not in (None, 0):
            raise ValueError("GAN accuracy requires model_index 0 (discriminator).")
        self.reset()

    @property
    def metric_name(self):
        return "accuracy"

    def reset(self):
        self.correct = 0
        self.total = 0

    def update(self, outputs, batch):
        real = outputs["real_logits"].detach()
        fake = outputs["fake_logits"].detach()
        self.correct += torch.count_nonzero(real >= 0).item()
        self.correct += torch.count_nonzero(fake < 0).item()
        self.total += real.numel() + fake.numel()

    def compute(self):
        if not self.total:
            raise ValueError("No discriminator predictions were available for accuracy.")
        return self.correct / self.total
