from ..base_metric import BaseMetric
from torchmetrics.image.fid import FrechetInceptionDistance

class FID(BaseMetric):
    """Frechet Inception Distance for generated and real image batches."""

    compute_on_validation = False

    def __init__(
        self,
        num_samples: int = 2048,
        feature: int = 2048,
        mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: tuple[float, float, float] = (0.229, 0.224, 0.225),
    ):
        if num_samples < 2:
            raise ValueError("num_samples must be at least 2 to compute FID.")

        self.num_samples = num_samples
        self.mean = mean
        self.std = std
        self._fid = FrechetInceptionDistance(
            feature=feature,
            normalize=False,
        )
        self.reset()
    
    @property
    def metric_name(self) -> str:
        return "fid"

    def reset(self):
        self._fid.reset()
        self._num_samples_seen = 0

    def update(self, outputs, batch):
        remaining = self.num_samples - self._num_samples_seen
        if remaining <= 0:
            return

        images = batch[0] if isinstance(batch, (tuple, list)) else batch
        real = self._to_uint8(images[:remaining])
        fake = self._to_uint8(outputs[:remaining])
        self._fid.to(real.device)
        self._fid.update(real, real=True)
        self._fid.update(fake, real=False)
        self._num_samples_seen += real.shape[0]

    def update_for_evaluation(self, model, task, outputs, batch):
        remaining = self.num_samples - self._num_samples_seen
        if remaining <= 0:
            return

        if isinstance(batch, (tuple, list)):
            images, labels = batch
            sampling_kwargs = {"class_labels": labels[:remaining]}
        else:
            images = batch
            sampling_kwargs = {}
        real = images[:remaining]

        ## Generate images using the diffusion model
        fake = task.process.sampling(
            model,
            shape=real.shape,
            device=str(real.device),
            **sampling_kwargs,
        )
        self.update(fake, real)

    def compute(self) -> float:
        if self._num_samples_seen < self.num_samples:
            raise ValueError(
                f"FID needs {self.num_samples} samples, but only "
                f"{self._num_samples_seen} were available."
            )
        return float(self._fid.compute().item())

    def _to_uint8(self, images):
        import torch

        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(
                "FID expects image batches with shape (N, 3, H, W). "
                f"Got {tuple(images.shape)}."
            )

        mean = images.new_tensor(self.mean).view(1, 3, 1, 1)
        std = images.new_tensor(self.std).view(1, 3, 1, 1)
        pixels = (images * std + mean).clamp(0, 1)
        return (pixels * 255).round().to(torch.uint8)
