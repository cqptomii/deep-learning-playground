from typing import NamedTuple

import torch
from torch import nn


class VAEOutput(NamedTuple):
    reconstruction: torch.Tensor
    z_mean: torch.Tensor
    z_log_var: torch.Tensor
    z: torch.Tensor


class VAE(nn.Module):
    """Compose an image encoder and a latent decoder with optional class conditioning.

    Encoders with feature metadata supply their deepest feature map. For other
    encoders, ``encoder_dim`` gives the width after flattening their features.
    The decoder accepts a vector of width ``latent_dim`` plus the width of
    the class embedding when conditioning is enabled.
    """

    def __init__(
        self,
        encoder: nn.Module,
        decoder: nn.Module,
        class_names: tuple[str, ...] = (),
        latent_dim: int = 32,
        encoder_dim: int | None = None,
        num_classes: int | None = None,
        class_embedding_dim: int = 16,
    ):
        super().__init__()
        
        if latent_dim < 1:
            raise ValueError("latent_dim must be positive.")
        
        if class_names:
            if num_classes is not None and num_classes != len(class_names):
                raise ValueError("num_classes must match the number of class names.")
            num_classes = len(class_names)

        self.encoder = encoder
        self.decoder = decoder
        self.latent_dim = latent_dim
        self.class_names = tuple(class_names)

        if encoder_dim is None:
            feature_channels = getattr(encoder, "feature_channels", None)
            if not feature_channels:
                raise ValueError("Set encoder_dim for an encoder without feature_channels.")
            self.pool = nn.AdaptiveAvgPool2d((2, 2))
            encoder_dim = feature_channels[-1] * 4
        else:
            self.pool = nn.Identity()
        
        if encoder_dim < 1:
            raise ValueError("encoder_dim must be positive.")

        self.class_embedding = None
        condition_dim = 0
        if num_classes is not None:
            
            if num_classes < 1 or class_embedding_dim < 1:
                raise ValueError("num_classes and class_embedding_dim must be positive.")
            
            self.class_embedding = nn.Embedding(num_classes, class_embedding_dim)
            condition_dim = class_embedding_dim

        self.to_mean = nn.Linear(encoder_dim + condition_dim, latent_dim)
        self.to_log_var = nn.Linear(encoder_dim + condition_dim, latent_dim)

    def _condition(self, features: torch.Tensor, class_labels: torch.Tensor | None) -> torch.Tensor:
        """Method to condition the features on class labels if class conditioning is enabled.

        Args:
            features (torch.Tensor): The features extracted from the encoder, typically of shape (batch_size, feature_dim).
            class_labels (torch.Tensor | None): The class labels for conditioning, expected to be of shape (batch_size,) if provided.

        Returns:
            torch.Tensor: The conditioned features, typically of shape (batch_size, feature_dim + class_embedding_dim).
        """
        
        ## If class conditioning is not enabled, return the features as is.
        if self.class_embedding is None:
            if class_labels is not None:
                raise ValueError("Set num_classes to use class labels with a VAE.")
            return features
        
        if class_labels is None or class_labels.shape != (features.size(0),):
            raise ValueError("Class-conditioned VAE requires one class label per sample.")
        if class_labels.dtype not in (torch.int32, torch.int64):
            raise ValueError("VAE class labels must be integer indices.")

        embedding = self.class_embedding(class_labels.to(device=features.device))
        return torch.cat((features, embedding.to(dtype=features.dtype)), dim=1)

    def encode(
        self, x: torch.Tensor, class_labels: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ## Encode the input into the latent space
        features = self.encoder(x)
        if isinstance(features, (tuple, list)):
            features = features[-1]
        conditioned = self._condition(self.pool(features).flatten(1), class_labels)

        ## Calculate the mean and log variance for the latent space
        return self.to_mean(conditioned), self.to_log_var(conditioned)

    @staticmethod
    def _reparameterize(mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        """Reparameterize trick implementation

        Args:
            mu (torch.Tensor): The mean
            log_var (torch.Tensor): The log variance 

        Returns:
            torch.Tensor: The reparameterized latent vector.
        """
        return mu + torch.exp(log_var / 2) * torch.randn_like(mu)

    def decode(self, z: torch.Tensor, class_labels: torch.Tensor | None = None) -> torch.Tensor:
        if z.ndim != 2 or z.size(1) != self.latent_dim:
            raise ValueError(f"Expected a latent tensor of shape (batch, {self.latent_dim}).")
        return self.decoder(self._condition(z, class_labels))

    def forward(self, x: torch.Tensor, class_labels: torch.Tensor | None = None) -> VAEOutput:
        z_mean, z_log_var = self.encode(x, class_labels)

        ### Reparameterization trick to sample from the latent space
        z = self._reparameterize(z_mean, z_log_var)

        ## Decode the latent representation back to the original space
        return VAEOutput(self.decode(z, class_labels), z_mean, z_log_var, z)

    @torch.no_grad()
    def sample(self, num_samples: int, class_labels: torch.Tensor | None = None) -> torch.Tensor:
        """Generate images by drawing latent vectors from the standard normal prior."""
        if num_samples < 1:
            raise ValueError("num_samples must be positive.")
        weight = self.to_mean.weight
        z = torch.randn(num_samples, self.latent_dim, device=weight.device, dtype=weight.dtype)
        return self.decode(z, class_labels)
