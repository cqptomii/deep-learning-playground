from .base_task import BaseTask
import torch
from typing import List
from ..metrics import BaseMetric

class DiffusionTask(BaseTask):
    def __init__(self, 
                train_metrics : List[BaseMetric], 
                test_metrics : List[BaseMetric],
                loss_fn,
                process
    ):
        """Diffusion Task constructor function

        Args:
            schedule (Baseschedule): An instance of a schedule that defines the diffusion process
        """
        ## Call the constructor of the BaseTask class to initialize the task with the provided metrics and loss function
        super().__init__(
            train_metrics, 
            test_metrics, 
            loss_fn
        )
        self.process = process
    
    def to_device(self, batch, device):
        """Move batch data to 

        Args:
            batch (_type_): _description_
            device (_type_): _description_
        """
        inputs, labels = batch
        
        return inputs.to(device) ## , labels.to(device)  ## Later
    

    def forward(self, model, batch):
        """Perform a forward pass through the diffusion model.

        Args:
            model (_type_): The diffusion model to perform the forward pass
            batch (_type_): Batch data containing inputs

        Returns:
            _type_: Model outputs after the forward pass
        """
        
        batch_size = self.get_batch_size(batch)
        batch_t = torch.randint(0, self.process.schedule.T, (batch_size,), device=batch.device).long()
        
        self.noise_target = torch.randn_like(batch)
        
        x_noisy = self.process.forward(batch, batch_t, self.noise_target)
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
        ## Compute the loss between the predicted noise and the true noise
        return self.loss_fn(self.noise_target, outputs)
    def get_batch_size(self, batch):
        """Get the batch size from the input batch data.

        Args:
            batch (_type_): Batch data containing inputs
        Returns:
            int: The size of the batch
        """
        return batch.size(0)