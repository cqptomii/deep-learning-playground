from .base_task import BaseTask
import math
from typing import List

import torch

from ..metrics import BaseMetric


class DiffusionTask(BaseTask):
    def __init__(
        self,
        train_metrics: List[BaseMetric],
        test_metrics: List[BaseMetric],
        loss_fn,
        process,
        class_conditioned: bool = False,
        lambda_vlb: float = 0.001,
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
        self.class_conditioned = class_conditioned
        self.class_names: tuple[str, ...] = ()
        if (
            isinstance(lambda_vlb, bool)
            or not isinstance(lambda_vlb, (int, float))
            or not math.isfinite(lambda_vlb)
            or lambda_vlb < 0
        ):
            raise ValueError("lambda_vlb must be a finite, non-negative number.")
        self.lambda_vlb = float(lambda_vlb)
    
    def to_device(self, batch, device):
        """Move batch data to 

        Args:
            batch (_type_): _description_
            device (_type_): _description_
        """
        inputs, labels = batch
        inputs = inputs.to(device)
        
        ## Return the inputs and labels if the task is class-conditioned
        if self.class_conditioned:
            return inputs, labels.to(device=device, dtype=torch.long)
        
        return inputs
    

    def forward(self, model, batch):
        """Perform a forward pass through the diffusion model.

        Args:
            model (_type_): The diffusion model to perform the forward pass
            batch (_type_): Batch data containing inputs

        Returns:
            _type_: Model outputs after the forward pass
        """
        
        inputs, labels = batch if self.class_conditioned else (batch, None)
        
        batch_t = torch.randint(
            0, self.process.schedule.T, (inputs.size(0),), device=inputs.device
        )
        
        ## Generate random noise to be added to the inputs for the diffusion process
        self.noise_target = torch.randn_like(inputs)
        
        ## Perform the forward pass through the diffusion process to obtain the noisy inputs
        x_noisy = self.process.forward(inputs, batch_t, self.noise_target)
        self.x_start = inputs
        self.x_noisy = x_noisy
        self.batch_t = batch_t
        
        if labels is not None:
            return model(x_noisy, batch_t, class_labels=labels)
        
        return model(x_noisy, batch_t)
    
    def compute_loss(self, outputs, batch):
        """Compute the loss between model outputs and true labels.

        Args:
            outputs (_type_): Model outputs after the forward pass
            batch (_type_): Batch data containing inputs
        Returns:
            _type_: Computed loss value
        """
        ## Compute the loss between the predicted noise and the true noise
        simple_loss = self.loss_fn(self.noise_target, outputs)
        if self.lambda_vlb == 0:
            return simple_loss

        vlb_loss = self.process.variational_bound_loss(
            self.x_start,
            self.x_noisy,
            outputs,
            self.batch_t,
        )
        return simple_loss + self.lambda_vlb * vlb_loss

    def get_batch_size(self, batch):
        """Get the batch size from the input batch data.

        Args:
            batch (_type_): Batch data containing inputs
        Returns:
            int: The size of the batch
        """
        inputs = batch[0] if self.class_conditioned else batch
        return inputs.size(0)
