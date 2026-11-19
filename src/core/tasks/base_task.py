from abc import ABC, abstractmethod
from typing import List
from torch import nn

from ..callback import CallbackRegistry
from ..metrics import BaseMetric
from ..visualization import BaseVisualizer

class BaseTask(ABC):

    def __init__(self, 
                train_metrics : List[BaseMetric], 
                test_metrics : List[BaseMetric],
                loss_fn = nn.CrossEntropyLoss()
    ):
            self._train_metrics = train_metrics
            self._test_metrics = test_metrics
            self.loss_fn = loss_fn
            
    @property
    def train_metrics(self):
        return self._train_metrics

    @property
    def test_metrics(self):
        return self._test_metrics

    @abstractmethod
    def to_device(self, batch, device):
        pass

    @abstractmethod
    def forward(self, model, batch):
        pass

    @abstractmethod
    def compute_loss(self, outputs, batch):
        pass

    @abstractmethod
    def get_batch_size(self, batch):
        pass
    
    
    def get_callbacks(self, callbacks : list[dict], visualizers : List[BaseVisualizer] = [], save_path : str = "visualizations") -> list:
        """Build the callbacks configured for this run.

        The metric logger and the visualization callback are appended after
        the callbacks requested by the user.

        Args:
            callbacks (dict | list): Callback configurations. A dictionary maps
                each callback name to its parameters.
            visualizers (list[BaseVisualizer]): Visualizers forwarded to the
                visualization callback.
            save_path (str): Directory where visualizations are written.

        Returns:
            list: The constructed callbacks.
        """
        return CallbackRegistry.build_all(
            callbacks,
            visualizers=visualizers,
            save_path=save_path,
        )
