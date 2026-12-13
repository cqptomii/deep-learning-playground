from dataclasses import dataclass

from ...configs import MetricConfig
from .accuracy import GANAccuracy
from .fid import GANFID


@dataclass
class GANMetricConfig(MetricConfig):
    model_index: int | None = None
