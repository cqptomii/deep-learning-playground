from pathlib import Path

import torch
from torchvision.transforms.functional import to_pil_image

from ..base_callback import BaseCallback


class VAEExampleCallback(BaseCallback):
    """Save validation inputs beside their VAE reconstructions."""

    def __init__(
        self,
        save_dir: str = "examples",
        example_amount: int = 5,
        frequency: int = 1,
        mean: tuple[float, ...] | None = None,
        std: tuple[float, ...] | None = None,
    ):
        if example_amount < 1:
            raise ValueError("example_amount must be at least 1.")
        if frequency < 1:
            raise ValueError("frequency must be at least 1.")
        if (mean is None) != (std is None):
            raise ValueError("Provide both mean and std to undo normalization.")
        if mean is not None and std is not None and (
            not mean or len(mean) != len(std)
        ):
            raise ValueError("mean and std must have the same nonzero length.")

        self.save_dir = Path(save_dir)
        self.example_amount = example_amount
        self.frequency = frequency
        self.mean = mean
        self.std = std

    def on_validation_end(self, trainer, metrics):
        if trainer.current_epoch % self.frequency == 0:
            self._save_examples(
                trainer,
                f"epoch_{trainer.current_epoch:03d}",
            )

    @torch.no_grad()
    def _save_examples(self, trainer, folder_name: str) -> None:
        if trainer.val_loader is None:
            return

        model = trainer.model
        was_training = model.training
        model.eval()
        directory = self.save_dir / folder_name
        saved = 0
        try:
            for batch in trainer.val_loader:
                batch = trainer.task.to_device(batch, trainer.device)
                outputs = trainer.task.forward(model, batch)
                inputs = batch[0] if trainer.task.class_conditioned else batch

                for original, reconstruction in zip(
                    inputs, outputs.reconstruction, strict=True
                ):
                    if saved >= self.example_amount:
                        return
                    comparison = torch.cat(
                        (
                            self._display_image(original),
                            self._display_image(reconstruction),
                        ),
                        dim=2,
                    )
                    directory.mkdir(parents=True, exist_ok=True)
                    to_pil_image(comparison).save(directory / f"sample_{saved:02d}.png")
                    saved += 1
        finally:
            model.train(was_training)

    def _display_image(self, image: torch.Tensor) -> torch.Tensor:
        image = image.detach().cpu().float()
        if self.mean is not None and self.std is not None:
            mean = image.new_tensor(self.mean).view(-1, 1, 1)
            std = image.new_tensor(self.std).view(-1, 1, 1)
            image = image * std + mean
        return image.clamp(0, 1)
