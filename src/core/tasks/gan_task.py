
from .base_task import BaseTask
from ..metrics import BaseMetric
from typing import List
from ..models.gan import DCGAN

class GANTask(BaseTask):
    
    def __init__(self,
                train_metrics : List[BaseMetric],
                test_metrics : List[BaseMetric],
                loss_fn = None 
    ):
        super().__init__(train_metrics, test_metrics, loss_fn)
        
    
    def to_device(self, batch, device : str):
        """Method to move the batch to the specified device

        Args:
            batch (_type_): _batch input data
            device (str) : Device to move the batch to 
        """
        return batch.to(device)
        
    
    def forward(self, model, batch):
        """Forward pass through the model

        Args:
            model (_type_): Model to perform the forward pass
            batch (_type_): Input batch data
        """
        return model(batch)
    
    def compute_loss(self, outputs, batch):
        """Method to compute the loss 

        Args:
            outputs (_type_): The predicted outputs from the model
            batch (_type_): The input batch data

        Returns:
            float: The computed loss value
        """
        return self.loss_fn(outputs, batch)
    
    def get_batch_size(self, batch):
        return batch.shape[0]
    
    