from .base_metric import BaseMetric
from ..configs import (
    ConfusionMatrixConfig,
    DiceConfig,
    IoUConfig,
    MetricConfig,
    PixelAccuracyConfig,
)
from .classification import AccuracyMetric
from .components import ConfusionMatrix
from .components.confusion_matrix import ConfusionMatrixMetric
from .diffusion import FID
from .gan import GANAccuracy, GANFID, GANMetricConfig
from .metric_registry import MetricRegistry
from .segmentation import DiceMetric, IOUMetric as IoUMetric, PixelAccuracyMetric
from .vae import VAEFID


def __init_metrics():
    """Initialize the metric registry with the available metrics."""
    MetricRegistry.register("classification", "accuracy", AccuracyMetric, MetricConfig)
    MetricRegistry.register(
        "classification",
        "confusion_matrix",
        ConfusionMatrixMetric,
        ConfusionMatrixConfig,
    )
    MetricRegistry.register("segmentation", "iou", IoUMetric, IoUConfig)
    MetricRegistry.register("segmentation", "dice", DiceMetric, DiceConfig)
    MetricRegistry.register(
        "segmentation",
        "pixel_accuracy",
        PixelAccuracyMetric,
        PixelAccuracyConfig,
    )
    MetricRegistry.register("diffusion", "fid", FID, MetricConfig)
    MetricRegistry.register("vae", "fid", VAEFID, MetricConfig)
    MetricRegistry.register("gan", "accuracy", GANAccuracy, GANMetricConfig)
    MetricRegistry.register("gan", "fid", GANFID, GANMetricConfig)
    
## Initialize the metrics registry
__init_metrics()



def get_metric(metric_type: str, metric_name: str, config: dict | None = None):
    """Fonction to retrieve the metric from the metric registry 

    Args:
        type (str): The type of the metric (e.g., classification, segmentation, detection).
        metric_name (str): The name of the metric to retrieve.
        config (dict, optional): The configuration for the metric. Defaults to {}.
    """
    return MetricRegistry.get(
        {"type": metric_type, "name": metric_name, **(config or {})}
    )


def get_metrics(metrics: list):
    """
    Function to retrieve a list of metrics from the metric registry.
    
    Args:
        metrics (list[Tuple[str, str]]): A list of tuples containing the type and name of each metric to retrieve.

    Returns:
        list[BaseMetric]: A list of the retrieved metrics.
    """
    metric_types = {
        "accuracy": "classification",
        "confusion_matrix": "classification",
        "iou": "segmentation",
        "dice": "segmentation",
        "pixel_accuracy": "segmentation",
        "fid": "diffusion",
        "vae_fid": "vae",
    }
    built = []
    for metric in metrics or []:
        if isinstance(metric, dict):
            built.append(MetricRegistry.get(metric))
        elif isinstance(metric, str):
            metric_type = metric_types.get(metric.lower())
            if metric_type is None:
                raise ValueError(f"Unknown metric: {metric}")
            built.append(get_metric(metric_type, metric))
        else:
            built.append(get_metric(metric[0], metric[1]))
    return built

__version__ = "1.0.0"
__all__ = [
    "AccuracyMetric",
    "BaseMetric",
    "ConfusionMatrix",
    "ConfusionMatrixMetric",
    "DiceMetric",
    "FID",
    "IoUMetric",
    "MetricRegistry",
    "PixelAccuracyMetric",
    "VAEFID",
    "get_metric",
    "get_metrics",
]