from __future__ import annotations

from typing import Callable, Dict

from .base_visualizer import BaseVisualizer
from .confusion_matrix_visualizer import ConfusionMatrixVisualizer
from .f1_score_visualizer import F1ScoreVisualizer
from .training_curve_visualizer import TrainingCurveVisualizer
from .utils import create_default_visualizers

VISUALIZERS_REGISTRY : Dict[str, Callable] = {
    "training_curve": TrainingCurveVisualizer,
    "confusion_matrix": ConfusionMatrixVisualizer,
    "f1_score": F1ScoreVisualizer
}

def process_visualizers(
    visualizers_config: dict | None = None,
    metric_names: list[str] | None = None,
) -> list[BaseVisualizer]:
    """Create the default visualizers and the ones requested in the configuration.

    Args:
        visualizers_config: Mapping of visualizer name to its parameters.
            ``None`` or an empty mapping keeps only the default visualizers.
        metric_names: Metric names computed by the task, without a split prefix.
            They select the default metric curves.

    Returns:
        list[BaseVisualizer]: Default visualizers followed by the configured ones.
    """
    visualizers = list(create_default_visualizers(metric_names))
    if not visualizers_config:
        return visualizers

    try:
        for visualizer_name, visualizer_config in visualizers_config.items():

            visualizer_name = visualizer_name.lower()

            if visualizer_name not in VISUALIZERS_REGISTRY:
                raise ValueError(f"Visualizer '{visualizer_name}' is not registered. Available visualizers: {list(VISUALIZERS_REGISTRY.keys())}")
            
            visualizer_class = VISUALIZERS_REGISTRY[visualizer_name]
            visualizer_instance = visualizer_class(**visualizer_config)
            visualizers.append(visualizer_instance)
    except Exception as e:
        raise ValueError(f"Error processing visualizers configuration: {e}")
    
    return visualizers


__version__ = "1.0.0"

__all__ = [
    "BaseVisualizer",
    "TrainingCurveVisualizer",
    "ConfusionMatrixVisualizer",
    "F1ScoreVisualizer"
]
