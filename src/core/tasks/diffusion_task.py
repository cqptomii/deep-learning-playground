from .base_task import BaseTask
import torch
from torch import nn
from typing import List
from ..metrics import BaseMetric
from ..models.diffusion import DDPM, NoiseSchedule

class DiffusionTask(BaseTask):
    def __init__(self, 
                train_metrics : List[BaseMetric], 
                test_metrics : List[BaseMetric],
                loss_fn,
                schedule : NoiseSchedule, 
                architecture : DDPM
    ):
        """Diffusion Task constructor function

        Args:
            scheduler (BaseScheduler): An instance of a scheduler that defines the diffusion process
        """
        ## Call the constructor of the BaseTask class to initialize the task with the provided metrics and loss function
        super().__init__(
            train_metrics, 
            test_metrics, 
            loss_fn
        )
        
        self.schedule = schedule
        self.architecture = architecture
    
    def to_device(self, batch, device):
        """Move batch data to 

        Args:
            batch (_type_): _description_
            device (_type_): _description_
        """
        return batch.to(device)
    

    def forward(self, model, batch):
        """Perform a forward pass through the diffusion model.

        Args:
            model (_type_): The diffusion model to perform the forward pass
            batch (_type_): Batch data containing inputs

        Returns:
            _type_: Model outputs after the forward pass
        """
        
        batch_size = self.get_batch_size(batch)
        batch_t = torch.randint(0, self.scheduler.T, (batch_size,), device=batch.device).long()
        
        noise = torch.randn_like(batch)
        
        x_noisy = self.architecture.forward(batch, batch_t, noise)
        predicted_noise = model(x_noisy, batch_t)
        
        return predicted_noise
    
    def compute_loss(self, outputs, batch):
        """Compute the loss between model outputs and true labels.

        Args:
            outputs (_type_): Model outputs after the forward pass
            batch (_type_): Batch data containing inputs
        Returns:
            _type_: Computed loss value
        """
        return self.loss_fn(outputs, batch)
    def get_batch_size(self, batch):
        """Get the batch size from the input batch data.

        Args:
            batch (_type_): Batch data containing inputs
        Returns:
            int: The size of the batch
        """
        return batch.size(0)