from .base_visualizer import BaseVisualizer
from .training_curve_visualizer import TrainingCurveVisualizer


def create_default_visualizers(
    metric_names: list[str] | None = None,
) -> list[BaseVisualizer]:
    """Create the loss curve and one curve for the metrics the task computes.

    Args:
        metric_names: Metric names reported by the task, without the
            ``train_`` or ``val_`` prefix. Accuracy is included only when the
            task actually computes it.

    Returns:
        list[BaseVisualizer]: The default visualizers.
    """
    visualizers: list[BaseVisualizer] = [
        TrainingCurveVisualizer(
            metrics=["train_loss", "val_loss"],
            stage="train",
            plot_title="Training and Validation Loss",
            plot_xlabel="Epoch",
            plot_ylabel="Loss",
        )
    ]

    series = []
    seen = set()
    for name in metric_names or []:
        if not name or name in seen:
            continue
        seen.add(name)
        series.append(f"train_{name}")
        series.append(f"val_{name}")

    if series:
        visualizers.append(
            TrainingCurveVisualizer(
                metrics=series,
                stage="train",
                plot_title="Training and Validation Metrics",
                plot_xlabel="Epoch",
                plot_ylabel="Score",
            )
        )

    return visualizers
