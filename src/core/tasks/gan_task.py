
import torch
from torch.nn.modules.batchnorm import _BatchNorm
from torch.nn.utils import clip_grad_norm_

from .base_task import BaseTask
from ..metrics import BaseMetric
from typing import List
from ..models.gan import DCGAN


class GANTask(BaseTask):
    """Train a DCGAN with two optimizers: the discriminator first, then the generator."""

    def __init__(self,
                train_metrics : List[BaseMetric],
                test_metrics : List[BaseMetric],
                loss_fn,
                class_conditioned : bool = False,
                mean : List[float] | None = None,
                std : List[float] | None = None
    ):
        super().__init__(train_metrics, test_metrics, loss_fn)
        self.class_conditioned = class_conditioned
        
        if (mean is None) != (std is None):
            raise ValueError("Both mean and std must be provided together.")
        
        
        self.mean = mean
        self.std = std

    def to_device(self, batch, device : str):
        """Move images and, when conditioned, labels to the device.

        Args:
            batch (_type_): Batch of (images, labels)
            device (str) : Device to move the batch to
        """
        images, labels = batch
        images = images.to(device)
        
        if self.mean is not None and self.std is not None:
            mean = images.new_tensor(self.mean).view(1, -1, 1, 1)
            std = images.new_tensor(self.std).view(1, -1, 1, 1)
            images = (images * std + mean) * 2 - 1
        
        if self.class_conditioned:
            return images, labels.to(device=device, dtype=torch.long)
        
        return images

    def parameter_groups(self, model: DCGAN) -> list:
        """Optimizer order: discriminator, then generator."""
        return [model.discriminator.parameters(), model.generator.parameters()]

    def example_images(self, model: DCGAN, batch):
        """Return real images and corresponding generated or reconstructed images.

        Args:
            model: The model to generate or reconstruct images.
            batch: A batch of data containing real images and possibly labels.

        Returns:
            tuple: A tuple of (real_images, generated_images).
        """
        images, labels = batch if self.class_conditioned else (batch, None)
        z = model.sample_noise(images.size(0), images.device)
        
        return images, model(z, class_labels=labels)

    def example_to_display(self, image, mean : list[float] | None = None, std : list[float] | None = None):
        """Method to convert images from the Gan task space to display pixels.
        the images are expected to be in the range [-1, 1] and will be converted to [0, 1].

        Args:
            image (_type_): _description_
            mean (_type_, optional): _description_. Defaults to None.
            std (_type_, optional): _description_. Defaults to None.

        Returns:
            _type_: _images converted to display pixels in the range [0, 1]. 
        """
        return (
            (image.detach().cpu().float() + 1) / 2
        ).clamp(0, 1)

    def forward(self, model: DCGAN, batch):
        """Score real and generated images with the discriminator.

        Args:
            model (DCGAN): The generator and discriminator
            batch (torch.Tensor): Real images
        """
        images, labels = batch if self.class_conditioned else (batch, None)
        
        ## Generate Random noise
        z = model.sample_noise(images.size(0), images.device)
        
        ## Generate fake images
        if self.class_conditioned:
            fake = model.generator(z, class_labels=labels)
            
            real_logits = model.discriminator(images, class_labels=labels)
            fake_logits = model.discriminator(fake, class_labels=labels)
        else:
            fake = model.generator(z)
            
            real_logits = model.discriminator(images)
            fake_logits = model.discriminator(fake)

        return {
            "real_logits": real_logits,
            "fake_logits": fake_logits,
            "fake_images": fake,
        }

    def compute_loss(self, outputs, batch):
        """Return separate discriminator and generator losses for evaluation."""
        real_logits = outputs["real_logits"]
        fake_logits = outputs["fake_logits"]
        d_loss = self._discriminator_loss(real_logits, fake_logits)
        g_loss = self.loss_fn(fake_logits, torch.ones_like(fake_logits))
        return {"d_loss": d_loss, "g_loss": g_loss}

    def scheduler_monitor(self, optimizer_index: int) -> str:
        if optimizer_index == 0:
            return "val_d_loss"
        if optimizer_index == 1:
            return "val_g_loss"
        raise ValueError("A GAN plateau scheduler requires the discriminator or generator optimizer.")

    def train_step(self, model: DCGAN, batch, optimizers, grad_clip=None):
        
        images, labels = batch if self.class_conditioned else (batch, None)
        
        ## Unpack the optimizers for the discriminator and generator
        optimizer_d, optimizer_g = optimizers
        use_clip = grad_clip not in [None, False]

        ## Generate random noise and fake images
        z = model.sample_noise(images.size(0), images.device)
        
        
        if self.class_conditioned:
            fake = model.generator(z, class_labels=labels)
        else:
            fake = model.generator(z)

        ## Discriminator step: the generated images are detached from the generator
        optimizer_d.zero_grad(set_to_none=True)
        
        if self.class_conditioned:
            real_logits = model.discriminator(images, class_labels=labels)
            fake_logits = model.discriminator(fake.detach(), class_labels=labels)
        else:
            real_logits = model.discriminator(images)
            fake_logits = model.discriminator(fake.detach())
        
        d_loss = self._discriminator_loss(real_logits, fake_logits)
        d_loss.backward()
        
        if use_clip:
            clip_grad_norm_(model.discriminator.parameters(), grad_clip)
        
        optimizer_d.step()

        ## Generator Training step: the discriminator should classify the fake images as real
        optimizer_g.zero_grad(set_to_none=True)
        batch_norms = [
            layer for layer in model.discriminator.modules()
            if isinstance(layer, _BatchNorm) and layer.training and layer.track_running_stats
        ]
        try:
            for layer in batch_norms:
                layer.track_running_stats = False
            if self.class_conditioned:
                generator_logits = model.discriminator(fake, class_labels=labels)
            else:
                generator_logits = model.discriminator(fake)
        finally:
            for layer in batch_norms:
                layer.track_running_stats = True
        
        g_loss = self.loss_fn(generator_logits, torch.ones_like(generator_logits))
        g_loss.backward()
        
        if use_clip:
            clip_grad_norm_(model.generator.parameters(), grad_clip)
        
        optimizer_g.step()

        outputs = {
            "real_logits": real_logits.detach(),
            "fake_logits": fake_logits.detach(),
            "fake_images": fake.detach(),
        }
        
        return outputs, (d_loss + g_loss).detach()

    def _discriminator_loss(self, real_logits, fake_logits):
        return (
            self.loss_fn(real_logits, torch.ones_like(real_logits))
            + self.loss_fn(fake_logits, torch.zeros_like(fake_logits))
        )

    def get_batch_size(self, batch):
        images = batch[0] if self.class_conditioned else batch
        return images.shape[0]
