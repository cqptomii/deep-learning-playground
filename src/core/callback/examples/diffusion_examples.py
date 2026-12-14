from pathlib import Path
import re

import torch
from torchvision.transforms.functional import to_pil_image

from ..base_callback import BaseCallback


class DiffusionExampleCallback(BaseCallback):
    """Save dataset examples and generated images after validation and testing.

    The examples and predictions folders hold PNGs in the original color
    space when mean and std are supplied. For a class-conditioned task, use
    the same filename for the real and generated image of each class.
    """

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
        if mean is not None and std is not None and (not mean or len(mean) != len(std)):
            raise ValueError("mean and std must have the same nonzero length.")

        self.save_dir = Path(save_dir)
        self.example_amount = example_amount
        self.frequency = frequency
        self.mean = mean
        self.std = std

    def on_validation_end(self, trainer, metrics):
        if trainer.current_epoch % self.frequency == 0:
            self._save_diffusion_examples(
                trainer, trainer.val_loader, f"epoch_{trainer.current_epoch:03d}"
            )

    def on_test_end(self, trainer, metrics):
        folder_name = getattr(trainer, "test_example_folder", None) or "test"
        self._save_diffusion_examples(trainer, trainer.test_loader, folder_name)

    @torch.no_grad()
    def _save_diffusion_examples(self, trainer, loader, folder_name: str) -> None:
        if loader is None:
            return
        ## If no loader is available, return early
        if loader is None:
            return

        class_conditioned = getattr(trainer.task, "class_conditioned", False)
        if class_conditioned:
            class_names = trainer.task.class_names
            
            if not class_names:
                raise ValueError("The diffusion task needs dataset classes to save examples by class.")
            
            ## Generate file names for each class
            file_names = []
            for index, name in enumerate(class_names):
                safe_name = re.sub(r"[^\w-]+", "_", name).strip("_")
                stem = f"class_{index:02d}_{safe_name}" if safe_name else f"class_{index:02d}"
                file_names.append(f"{stem}.png")
            
            ## Generate class labels
            class_labels = torch.arange(len(class_names), device=trainer.device)
            sampling_kwargs = {"class_labels": class_labels}
        else:
            file_names = [f"sample_{index:02d}.png" for index in range(self.example_amount)]
            sampling_kwargs = {}

        examples = self._collect_examples(loader, len(file_names), class_conditioned)
        ## If no examples were collected, return early
        if not examples:
            return
        
        example_names = [file_names[index] for index in examples]
        real_images = torch.stack(list(examples.values()))

        shape = torch.Size((len(file_names), *real_images.shape[1:]))
        model = trainer.evaluation_model
        was_training = model.training
        model.eval()
        try:
            predictions = trainer.task.process.sampling(
                model, shape, device=str(trainer.device), **sampling_kwargs
            )
        finally:
            model.train(was_training)

        directory = self.save_dir / folder_name
        self._write_images(directory / "examples", real_images, example_names)
        self._write_images(directory / "predictions", predictions, file_names)

    @staticmethod
    def _collect_examples(loader, count: int, class_conditioned: bool) -> dict[int, torch.Tensor]:
        examples = {}
        for inputs, labels in loader:
            if class_conditioned:
                indices = (int(label) for label in labels)
            else:
                start = len(examples)
                indices = range(start, start + inputs.size(0))

            for index, image in zip(indices, inputs, strict=True):
                if 0 <= index < count and index not in examples:
                    examples[index] = image.clone()
            if len(examples) == count:
                break
        return examples

    def _write_images(self, directory: Path, images: torch.Tensor, file_names: list[str]) -> None:
        images = images.cpu()
        if self.mean is not None and self.std is not None:
            mean = images.new_tensor(self.mean).view(-1, 1, 1)
            std = images.new_tensor(self.std).view(-1, 1, 1)
            images = images * std + mean

        directory.mkdir(parents=True, exist_ok=True)
        for file_name, image in zip(file_names, images.clamp(0, 1), strict=True):
            to_pil_image(image).save(directory / file_name)
