import torch
from torch import nn

from .dc_generator import DCGenerator
from .discriminator import Discriminator


class DCGAN(nn.Module):
    """Generator and discriminator grouped in one module.

    The trainer sees a single model. ``forward`` generates images from latent
    vectors; the GAN task uses ``generator`` and ``discriminator`` directly.
    """

    def __init__(
        self,
        latent_dim: int = 128,
        base_channels: int = 64,
        channels: int = 3,
        num_classes: int | None = None,
        class_embedding_dim: int = 128,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.generator = DCGenerator(
            latent_dim=latent_dim,
            base_channels=base_channels,
            image_shape=(channels, 32, 32),
            num_classes=num_classes,
            class_embedding_dim=class_embedding_dim,
        )
        self.discriminator = Discriminator(
            in_channels=channels,
            base_channels=base_channels,
            num_classes=num_classes,
        )

    def sample_noise(self, batch_size: int, device) -> torch.Tensor:
        """Draw latent vectors of shape (batch_size, latent_dim)."""
        return torch.randn(batch_size, self.latent_dim, device=device)

    def forward(self, z: torch.Tensor, class_labels: torch.Tensor | None = None) -> torch.Tensor:
        return self.generator(z, class_labels=class_labels)
