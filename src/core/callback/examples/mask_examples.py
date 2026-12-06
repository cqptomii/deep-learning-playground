import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Patch

from ..base_callback import BaseCallback

_PALETTE = np.array(
    [
        [0, 0, 0],
        [230, 25, 75],
        [60, 180, 75],
        [255, 225, 25],
        [67, 99, 216],
        [245, 130, 49],
        [145, 30, 180],
        [66, 212, 244],
        [240, 50, 230],
        [191, 239, 69],
        [170, 255, 195],
        [128, 128, 128],
    ],
    dtype=np.uint8,
)
## Distinct from the class palette: orange is extra predicted area, cyan is
## a missed object, and purple is a swap between two foreground classes.
_FALSE_POSITIVE = np.array([255, 140, 0], dtype=np.float32)
_FALSE_NEGATIVE = np.array([0, 190, 255], dtype=np.float32)
_WRONG_CLASS = np.array([190, 0, 220], dtype=np.float32)
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)
_POSTPROCESS_TITLES = {
    "opening": "Opening",
    "closing": "Closing",
    "largest_component": "Largest animal",
}


class MaskExampleCallback(BaseCallback):
    """Save a few predicted masks next to the real masks.

    Validation examples are written every ``frequency`` epochs. Test examples
    are written once, at the end of evaluation. Files go under ``save_dir``.

    When ``error_map`` is set, each file also shows where the prediction
    disagrees with the ground truth. Brighter pixels are mistakes the model
    made with a lower probability on the true class.

    ``class_names`` labels the colors of the ground truth and the prediction,
    in class-index order.
    """

    def __init__(
        self,
        save_dir: str = "examples",
        num_examples: int = 4,
        frequency: int = 1,
        error_map: bool = True,
        class_names: list | None = None,
    ):
        if num_examples < 1:
            raise ValueError("num_examples must be at least 1.")
        if frequency < 1:
            raise ValueError("frequency must be at least 1.")
        self.save_dir = save_dir
        self.num_examples = num_examples
        self.frequency = frequency
        self.error_map = bool(error_map)
        self.class_names = [str(name) for name in class_names] if class_names else None

    def on_validation_end(self, trainer, metrics):
        if trainer.current_epoch % self.frequency != 0:
            return
        self._save_split(
            trainer,
            trainer.val_loader,
            f"epoch_{trainer.current_epoch:03d}",
        )

    def on_test_end(self, trainer, metrics):
        folder = getattr(trainer, "test_example_folder", None) or "test"
        self._save_split(trainer, trainer.test_loader, folder)

    @torch.no_grad()
    def _save_split(self, trainer, loader, folder_name: str) -> None:
        if loader is None:
            return

        was_training = trainer.model.training
        trainer.model.eval()
        saved = 0
        directory = os.path.join(self.save_dir, folder_name)
        try:
            for batch in loader:
                batch = trainer.task.to_device(batch, trainer.device)
                images = batch[0]
                masks = batch[1]
                if not _is_spatial_mask(masks):
                    return
                outputs = trainer.task.forward(trainer.model, batch)
                predictions, probabilities = _prediction_outputs(outputs)
                postprocessed = [
                    (name, processor.apply(outputs))
                    for name, processor in getattr(trainer, "postprocessors", [])
                ]
                labels = _target_labels(masks)
                os.makedirs(directory, exist_ok=True)
                for index in range(images.shape[0]):
                    if saved >= self.num_examples:
                        return
                    sample_probabilities = None
                    if probabilities is not None:
                        sample_probabilities = probabilities[index]
                    _write_comparison(
                        images[index],
                        labels[index],
                        predictions[index],
                        os.path.join(directory, f"sample_{saved:02d}.png"),
                        probabilities=sample_probabilities,
                        error_map=self.error_map,
                        class_names=self.class_names,
                        postprocessed=[
                            (name, processed[index])
                            for name, processed in postprocessed
                        ],
                    )
                    saved += 1
        finally:
            if was_training:
                trainer.model.train()


def _is_spatial_mask(masks) -> bool:
    """Return whether the batch target is an image-shaped mask."""
    return torch.is_tensor(masks) and masks.ndim in (3, 4)


def _prediction_outputs(outputs):
    """Return class labels and, when logits are available, class probabilities."""
    if isinstance(outputs, dict):
        outputs = outputs["out"]
    if outputs.ndim == 4:
        return outputs.argmax(dim=1), torch.softmax(outputs, dim=1)
    if outputs.ndim == 3:
        return outputs, None
    raise ValueError(
        "Mask predictions must have shape (N, C, H, W) or (N, H, W). "
        f"Got {tuple(outputs.shape)}."
    )


def _target_labels(masks: torch.Tensor) -> torch.Tensor:
    if masks.ndim == 4 and masks.shape[1] == 1:
        masks = masks[:, 0]
    elif masks.ndim == 4:
        masks = masks.argmax(dim=1)
    return masks


def _write_comparison(
    image,
    mask,
    prediction,
    path: str,
    probabilities=None,
    error_map: bool = True,
    class_names=None,
    postprocessed=None,
) -> None:
    panels = [
        _display_image(image),
        _colorize(mask),
        _colorize(prediction),
    ]
    titles = ["Image", "Ground truth", "Prediction"]
    legend = []
    if error_map:
        error_panel, legend = _error_image(mask, prediction, probabilities)
        panels.append(error_panel)
        titles.append("Error map")
    postprocessed = list(postprocessed or [])
    if not postprocessed:
        _write_row(panels, titles, path, class_names, legend)
        return

    bottom_panels = [_colorize(processed) for _name, processed in postprocessed]
    bottom_titles = [_postprocess_title(name) for name, _processed in postprocessed]
    columns = max(len(panels), len(bottom_panels))
    figure, axes = plt.subplots(2, columns, figsize=(3 * columns, 6.2))
    axes = np.array(axes, dtype=object).reshape(2, columns)
    for axis in axes.ravel():
        axis.axis("off")
    for column, (panel, title) in enumerate(zip(panels, titles)):
        axes[0, column].imshow(panel)
        axes[0, column].set_title(title)
    for column, (panel, title) in enumerate(zip(bottom_panels, bottom_titles)):
        axes[1, column].imshow(panel)
        axes[1, column].set_title(title)
    _add_legends(axes[0], class_names, legend)
    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def _write_row(panels, titles, path, class_names, legend) -> None:
    figure, axes = plt.subplots(1, len(panels), figsize=(3 * len(panels), 3))
    if len(panels) == 1:
        axes = [axes]
    for axis, panel, title in zip(axes, panels, titles):
        axis.imshow(panel)
        axis.set_title(title)
        axis.axis("off")
    _add_legends(axes, class_names, legend)
    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def _add_legends(axes, class_names, legend) -> None:
    if class_names and len(axes) > 1:
        axes[1].legend(
            handles=_class_handles(class_names),
            loc="upper center",
            bbox_to_anchor=(0.5, -0.04),
            ncol=len(class_names),
            frameon=False,
            fontsize=8,
        )
    if legend:
        axes[-1].legend(
            handles=_legend_handles(legend),
            loc="upper center",
            bbox_to_anchor=(0.5, -0.04),
            ncol=len(legend),
            frameon=False,
            fontsize=8,
        )


def _postprocess_title(name: str) -> str:
    return _POSTPROCESS_TITLES.get(name, name.replace("_", " "))


def _display_image(image: torch.Tensor) -> np.ndarray:
    """Return an RGB image in the range 0-1, undoing ImageNet normalization."""
    picture = image.detach().cpu().float()
    if picture.ndim == 2:
        picture = picture.unsqueeze(0)
    if picture.shape[0] == 1:
        picture = picture.repeat(3, 1, 1)
    elif picture.shape[0] > 3:
        picture = picture[:3]

    minimum = float(picture.min())
    maximum = float(picture.max())
    if minimum < 0 and picture.shape[0] == 3:
        mean = torch.tensor(_IMAGENET_MEAN).view(3, 1, 1)
        std = torch.tensor(_IMAGENET_STD).view(3, 1, 1)
        picture = picture * std + mean
    elif maximum > 1.5:
        picture = picture / 255.0

    picture = picture.clamp(0, 1)
    return picture.permute(1, 2, 0).numpy()


def _error_image(mask, prediction, probabilities=None):
    """Color pixels whose predicted class differs from the ground truth.

    False positives are orange, false negatives are cyan, and a swap between
    two foreground classes is purple. The color is scaled by ``1 - P(true
    class)`` when probabilities are available, so a confident mistake is
    brighter than a near miss. Matching pixels stay black.
    """
    labels = _label_array(mask)
    predicted = _label_array(prediction)
    if predicted.shape != labels.shape:
        raise ValueError(
            "Prediction and ground truth must share the same spatial shape. "
            f"Got {predicted.shape} and {labels.shape}."
        )

    severity = _mistake_severity(labels, probabilities)
    valid = labels >= 0
    mismatch = (predicted != labels) & valid
    false_positive = mismatch & (labels == 0)
    false_negative = mismatch & (predicted == 0) & (labels > 0)
    wrong_class = mismatch & (predicted > 0) & (labels > 0)

    colored = np.zeros((*labels.shape, 3), dtype=np.float32)
    legend = []
    for mask_pixels, color, caption in (
        (false_positive, _FALSE_POSITIVE, "False positive"),
        (false_negative, _FALSE_NEGATIVE, "False negative"),
        (wrong_class, _WRONG_CLASS, "Wrong class"),
    ):
        if not mask_pixels.any():
            continue
        colored[mask_pixels] = color * severity[mask_pixels, None]
        legend.append((caption, color))
    return np.clip(colored, 0, 255).astype(np.uint8), legend


def _label_array(mask: torch.Tensor) -> np.ndarray:
    labels = mask.detach().cpu().round().long().numpy()
    if labels.ndim == 3:
        labels = labels.squeeze(0)
    return labels


def _mistake_severity(labels: np.ndarray, probabilities) -> np.ndarray:
    """Return one minus the probability of the true class, or 1 without it."""
    if probabilities is None:
        return np.ones(labels.shape, dtype=np.float32)

    scores = probabilities.detach().cpu().float()
    if scores.ndim != 3:
        raise ValueError(
            "Class probabilities must have shape (C, H, W). "
            f"Got {tuple(scores.shape)}."
        )
    class_count, height, width = scores.shape
    if (height, width) != labels.shape:
        raise ValueError(
            "Probabilities and ground truth must share the same spatial shape. "
            f"Got {(height, width)} and {labels.shape}."
        )
    safe_labels = np.clip(labels, 0, class_count - 1)
    index = torch.from_numpy(safe_labels).long().unsqueeze(0)
    true_class_probability = scores.gather(0, index).squeeze(0).numpy()
    return np.clip(1.0 - true_class_probability, 0.0, 1.0).astype(np.float32)


def _class_handles(class_names):
    """One legend entry per class, using the same colors as the masks."""
    handles = []
    for index, name in enumerate(class_names):
        color = _PALETTE[index % len(_PALETTE)] / 255.0
        handles.append(Patch(facecolor=color, edgecolor="0.75", label=str(name)))
    return handles


def _legend_handles(legend):
    return [
        Patch(facecolor=color / 255.0, edgecolor="none", label=caption)
        for caption, color in legend
    ]


def _colorize(mask: torch.Tensor) -> np.ndarray:
    labels = mask.detach().cpu().round().long().numpy()
    if labels.ndim == 3:
        labels = labels.squeeze(0)
    colored = np.zeros((*labels.shape, 3), dtype=np.uint8)
    valid = labels >= 0
    colored[valid] = _PALETTE[labels[valid] % len(_PALETTE)]
    return colored
