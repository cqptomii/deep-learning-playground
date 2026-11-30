import matplotlib.pyplot as plt

from .base_visualizer import BaseVisualizer
from .metric_values import scalar_value, show_figure


class TrainingCurveVisualizer(BaseVisualizer):

    def __init__(
        self,
        metrics: list[str] | None = None,
        stage: str = "train",
        plot_title: str = "Training Curves",
        plot_xlabel: str = "Epoch",
        plot_ylabel: str = "Value",
    ):
        super().__init__(stage=stage)

        self.metrics_history = []
        self.metrics = list(metrics) if metrics else [
            "train_loss",
            "val_loss",
            "train_accuracy",
            "val_accuracy",
        ]
        self.plot_title = plot_title
        self.plot_xlabel = plot_xlabel
        self.plot_ylabel = plot_ylabel
        self._plot = None
        self._ax = None

    def update(self, trainer, metrics: dict):
        self.metrics_history.append(dict(metrics))

    def render(self):
        if not self.metrics_history:
            raise ValueError(
                "No metrics to render. Please update the visualizer with metrics first."
            )

        if self._plot is None:
            self._plot, self._ax = plt.subplots(figsize=(10, 6))
        else:
            self._ax.clear()

        epochs = list(range(1, len(self.metrics_history) + 1))
        plotted_metrics = False

        for metric in self.metrics:
            values = [
                scalar_value(epoch_metrics.get(metric))
                for epoch_metrics in self.metrics_history
            ]
            if not any(value is not None for value in values):
                continue
            self._ax.plot(epochs, values, marker="o", label=metric)
            plotted_metrics = True

        if not plotted_metrics:
            names = ", ".join(self.metrics)
            raise ValueError(f"None of the requested metrics were found: {names}.")

        self._ax.set_xlabel(self.plot_xlabel)
        self._ax.set_ylabel(self.plot_ylabel)
        self._ax.set_title(self.plot_title)
        self._ax.set_xticks(epochs)
        if len(epochs) == 1:
            self._ax.set_xlim(0.5, 1.5)
        self._ax.grid(True, alpha=0.3)
        self._ax.legend()
        self._plot.tight_layout()
        show_figure(self._plot)

    def save(self, path: str):
        if self._plot is None:
            raise ValueError("No plot to save. Please render the visualizer first.")
        self._plot.savefig(path, bbox_inches="tight")

    def clear(self):
        self.metrics_history.clear()
        if self._plot is not None:
            plt.close(self._plot)
        self._plot = None
        self._ax = None
