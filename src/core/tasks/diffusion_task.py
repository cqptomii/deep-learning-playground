from .base_task import BaseTask
import torch
from ..models.diffusion import DDPM

class DiffusionTask(BaseTask):
    def __init__(self, scheduler, architecture : DDPM):
        """Diffusion Task constructor function

        Args:
            scheduler (BaseScheduler): An instance of a scheduler that defines the diffusion process
        """
        self.scheduler = scheduler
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