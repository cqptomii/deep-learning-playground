from .metric_values import macro_f1, scalar_value
from .training_curve_visualizer import TrainingCurveVisualizer


class F1ScoreVisualizer(TrainingCurveVisualizer):
    """Plot the F1 score at each epoch.

    A scalar ``f1`` or ``dice`` value is used directly. Otherwise the score is
    computed from ``tp`` / ``fp`` / ``fn`` or from a confusion matrix.
    """

    def __init__(self, stage: str = "train", metrics: list[str] | None = None):
        super().__init__(
            metrics=metrics or ["train_f1", "val_f1"],
            stage=stage,
            plot_title="F1 Score",
            plot_xlabel="Epoch",
            plot_ylabel="F1",
        )

    def update(self, trainer, metrics: dict):
        enriched = dict(metrics)
        for prefix in ("train", "val", "test"):
            f1_key = f"{prefix}_f1"
            if scalar_value(enriched.get(f1_key)) is not None:
                continue
            score = _binary_f1(enriched, prefix)
            if score is None:
                score = macro_f1(enriched.get(f"{prefix}_confusion_matrix"))
            if score is None:
                score = scalar_value(enriched.get(f"{prefix}_dice"))
            if score is not None:
                enriched[f1_key] = score
        super().update(trainer, enriched)


def _binary_f1(metrics: dict, prefix: str) -> float | None:
    true_positive = scalar_value(metrics.get(f"{prefix}_tp"))
    false_positive = scalar_value(metrics.get(f"{prefix}_fp"))
    false_negative = scalar_value(metrics.get(f"{prefix}_fn"))
    if None in (true_positive, false_positive, false_negative):
        return None
    denominator = 2 * true_positive + false_positive + false_negative
    if denominator == 0:
        return 0.0
    return (2 * true_positive) / denominator
