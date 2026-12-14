import math

import torch
from torch import nn

from ..metrics import BaseMetric
from ..models.vae import VAE, VAEOutput
from .base_task import BaseTask


class VAETask(BaseTask):
    """Train on image reconstruction and regularize the latent distribution."""

    def __init__(
        self,
        train_metrics: list[BaseMetric],
        test_metrics: list[BaseMetric],
        loss_fn: nn.Module,
        class_conditioned: bool = False,
        beta_kl: float = 1.0,
    ):
        super().__init__(train_metrics, test_metrics, loss_fn)
        
        ## Check if the beta_kl is finite and nonnegative
        if not math.isfinite(beta_kl) or beta_kl < 0:
            raise ValueError("beta_kl must be finite and nonnegative.")
        
        
        self.beta_kl = beta_kl
        self.class_conditioned = class_conditioned
        self.class_names: tuple[str, ...] = ()

    def to_device(self, batch, device : str):
        """Method to move the batch data to the specified device

        Args:
            batch (_type_): Batch data containing inputs and labels
            device (str): Device to move the data to (e.g., 'cpu' or 'cuda')

        Returns:
            _type_: Batch data moved to the specified device
        """
        inputs, labels = batch
        inputs = inputs.to(device)

        ## Return the inputs and labels if the task is class-conditioned
        if self.class_conditioned:
            return inputs, labels.to(device=device, dtype=torch.long)
        return inputs

    def forward(self, model: VAE, batch) -> VAEOutput:
        """Method to process the forward pass into the VAE

        Args:
            model (VAE): The VAE model to process the inputs
            batch (_type_): Batch data containing inputs and labels

        Returns:
            VAEOutput: The output of the VAE model containing reconstruction and latent variables
        """
        inputs, labels = batch if self.class_conditioned else (batch, None)
        return model(inputs, class_labels=labels)

    def example_images(self, model: VAE, batch):
        """Return the real images with the image predicted by the VAE

        Args:
            model (VAE): VAE model to generate or reconstruct images
            batch (_type_): Batch data containing real images and possibly labels

        Returns:
            _type_: A tuple of (real_images, generated_images) where real_images are the original images from the batch and generated_images are the corresponding images produced by the VAE model.
        """
        inputs = batch[0] if self.class_conditioned else batch
        return inputs, self.forward(model, batch).reconstruction

    def compute_loss(self, outputs: VAEOutput, batch) -> torch.Tensor:
        """Method to compute the loss associated with outputs predicted

        Args:
            outputs (VAEOutput): The output of the VAE model containing reconstruction and latent variables
            batch (_type_): Batch data containing inputs and labels

        Raises:
            ValueError:  If the reconstructed output shape does not match the input shape

        Returns:
            torch.Tensor: The computed loss value for the given outputs and batch
        """
        inputs = batch[0] if self.class_conditioned else batch
        
        ## Check if the reconstructed output shape matches the input shape
        if outputs.reconstruction.shape != inputs.shape:
            raise ValueError(
                f"The VAE reconstructed shape {tuple(outputs.reconstruction.shape)} "
                f"must match input shape {tuple(inputs.shape)}."
            )
            
        ## Compute the reconstruction loss using the specified loss function
        reconstruction_loss = self.loss_fn(outputs.reconstruction, inputs)
        
        ## Compute the KL divergence loss for the latent variables
        z_mean, z_log_var = outputs.z_mean, outputs.z_log_var
        kl = 0.5 * (z_mean.square() + z_log_var.expm1() - z_log_var).sum(dim=1).mean()

        ## The reconstruction loss is averaged over pixels, so use the same scale for KL.
        pixels_per_image = inputs.flatten(1).size(1)
        return reconstruction_loss + self.beta_kl * kl / pixels_per_image

    def get_batch_size(self, batch) -> int:
        """Method to get the current size of the specified batch

        Args:
            batch (_type_): Batch data containing inputs and labels

        Returns:
            int: The size of the batch, which is the number of samples in the batch
        """
        inputs = batch[0] if self.class_conditioned else batch
        return inputs.size(0)
