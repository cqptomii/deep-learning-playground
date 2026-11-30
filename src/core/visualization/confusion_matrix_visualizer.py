import matplotlib.pyplot as plt
import numpy as np

from .base_visualizer import BaseVisualizer
from .metric_values import lookup_metric, show_figure


class ConfusionMatrixVisualizer(BaseVisualizer):

    def __init__(
        self,
        classes: list | None = None,
        stage: str = "test",
        metric: str = "confusion_matrix",
    ):
        super().__init__(stage=stage)
        self.classes = classes
        self.metric = metric
        self.confusion_matrix = None
        self.plot_title = "Confusion Matrix"
        self._plot = None
        self._ax = None
        self._image = None

    def update(self, trainer, metrics: dict):
        value = lookup_metric(metrics, self.metric, self.stage)
        if value is not None:
            self.confusion_matrix = value

    def render(self):
        if self.confusion_matrix is None:
            raise ValueError(
                "No confusion matrix to render. "
                "Please update the visualizer with metrics first."
            )

        matrix = np.asarray(self.confusion_matrix)
        if matrix.ndim != 2 or matrix.size == 0:
            raise ValueError("The confusion matrix must be a non-empty 2D array.")

        if self._plot is None:
            self._plot, self._ax = plt.subplots(figsize=(7, 6))
            self._image = self._ax.imshow(
                matrix,
                interpolation="nearest",
                cmap=plt.cm.Blues,
            )
            self._plot.colorbar(self._image, ax=self._ax)
        else:
            self._image.set_data(matrix)
            self._image.set_clim(vmin=0, vmax=max(float(matrix.max()), 1))

        self._ax.set_title(self.plot_title)
        self._ax.set_xlabel("Predicted label")
        self._ax.set_ylabel("True label")

        if self.classes:
            self._ax.set_xticks(range(len(self.classes)))
            self._ax.set_yticks(range(len(self.classes)))
            self._ax.set_xticklabels(self.classes, rotation=45, ha="right")
            self._ax.set_yticklabels(self.classes)
        else:
            count = matrix.shape[0]
            self._ax.set_xticks(range(count))
            self._ax.set_yticks(range(count))

        for text in list(self._ax.texts):
            text.remove()

        threshold = float(matrix.max()) / 2 if matrix.size else 0
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                value = matrix[row, column]
                number = float(value)
                label = str(int(number)) if number.is_integer() else f"{number:.2f}"
                self._ax.text(
                    column,
                    row,
                    label,
                    ha="center",
                    va="center",
                    color="white" if number > threshold else "black",
                )

        self._plot.tight_layout()
        show_figure(self._plot)

    def save(self, path: str):
        if self._plot is None:
            raise ValueError("No plot to save. Please render the visualizer first.")
        self._plot.savefig(path, bbox_inches="tight")

    def clear(self):
        self.confusion_matrix = None
        if self._plot is not None:
            plt.close(self._plot)
        self._plot = None
        self._ax = None
        self._image = None
