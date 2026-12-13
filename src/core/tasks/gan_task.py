
import torch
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
                mean : List[float] | None = None,
                std : List[float] | None = None
    ):
        super().__init__(train_metrics, test_metrics, loss_fn)
        self.mean = mean
        self.std = std

    def to_device(self, batch, device : str):
        """Keep only the images, move them to the device and map them to [-1, 1].

        Args:
            batch (_type_): Batch of (images, labels)
            device (str) : Device to move the batch to
        """
        images, _ = batch
        images = images.to(device)
        if self.mean is None or self.std is None:
            return images

        mean = torch.tensor(self.mean, device=device).view(1, -1, 1, 1)
        std = torch.tensor(self.std, device=device).view(1, -1, 1, 1)
        return (images * std + mean) * 2 - 1

    def parameter_groups(self, model: DCGAN) -> list:
        """Optimizer order: discriminator, then generator."""
        return [model.discriminator.parameters(), model.generator.parameters()]

    def forward(self, model: DCGAN, batch):
        """Score real and generated images with the discriminator.

        Args:
            model (DCGAN): The generator and discriminator
            batch (torch.Tensor): Real images
        """
        ## Generate Random noise
        z = model.sample_noise(batch.size(0), batch.device)
        
        ## Generate fake images
        fake = model.generator(z)
        
        ## Score real and fake images with the discriminator
        return {
            "real_logits": model.discriminator(batch),
            "fake_logits": model.discriminator(fake),
            "fake_images": fake,
        }

    def compute_loss(self, outputs, batch):
        """Sum of the discriminator and generator losses (used for validation)."""
        real_logits = outputs["real_logits"]
        fake_logits = outputs["fake_logits"]
        d_loss = self._discriminator_loss(real_logits, fake_logits)
        g_loss = self.loss_fn(fake_logits, torch.ones_like(fake_logits))
        return d_loss + g_loss

    def train_step(self, model: DCGAN, batch, optimizers, grad_clip=None):
        optimizer_d, optimizer_g = optimizers
        use_clip = grad_clip not in [None, False]

        z = model.sample_noise(batch.size(0), batch.device)
        
        fake = model.generator(z)

        ## Discriminator step: the generated images are detached from the generator
        optimizer_d.zero_grad(set_to_none=True)
        real_logits = model.discriminator(batch)
        fake_logits = model.discriminator(fake.detach())
        d_loss = self._discriminator_loss(real_logits, fake_logits)
        d_loss.backward()
        if use_clip:
            clip_grad_norm_(model.discriminator.parameters(), grad_clip)
        optimizer_d.step()

        ## Generator step: the discriminator should classify the fake images as real
        optimizer_g.zero_grad(set_to_none=True)
        generator_logits = model.discriminator(fake)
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
        return batch.shape[0]
