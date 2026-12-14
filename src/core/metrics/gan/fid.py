import torch

from ..diffusion.fid import FID


class GANFID(FID):
    """FID between real and generated GAN images in the [-1, 1] range."""

    def __init__(
        self, num_samples: int = 2048, feature: int = 2048,
        model_index: int | None = None, compute_on_validation: bool = False,
    ):
        if model_index not in (None, 1):
            raise ValueError("GAN FID requires model_index 1 (generator).")
        self.compute_on_validation = compute_on_validation
        super().__init__(num_samples=num_samples, feature=feature)

    def update(self, outputs, batch):
        super().update(outputs["fake_images"], batch)

    def update_for_evaluation(self, model, task, outputs, batch):
        self.update(outputs, batch)

    def _to_uint8(self, images):
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(
                "FID expects image batches with shape (N, 3, H, W). "
                f"Got {tuple(images.shape)}."
            )
        return (((images + 1) / 2).clamp(0, 1) * 255).round().to(torch.uint8)