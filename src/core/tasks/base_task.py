from abc import ABC, abstractmethod
from typing import List
from torch import nn
from torch.nn.utils import clip_grad_norm_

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

    def parameter_groups(self, model) -> list:
        """Return the parameters each optimizer must update, in optimizer order.

            Tasks that train several sub-networks with their own optimizer, such as
            a GAN, override this method.
        """
        return [
            model.parameters()
        ]

    def train_step(self, model, batch, optimizers, grad_clip=None):
        """Run one optimization step on a batch.

        Args:
            model: Model to train.
            batch: Batch already moved to the device.
            optimizers (list): One optimizer per entry of ``parameter_groups``.
            grad_clip: Maximum gradient norm, or None/False to disable clipping.

        Returns:
            tuple: The outputs used to update the metrics and the detached loss.
        """
        optimizer = optimizers[0]
        optimizer.zero_grad(set_to_none=True)

        outputs = self.forward(model, batch)
        loss = self.compute_loss(outputs, batch)
        loss.backward()

        if grad_clip not in [None, False]:
            clip_grad_norm_(model.parameters(), grad_clip)

        optimizer.step()
        return outputs, loss.detach()
    
    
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
