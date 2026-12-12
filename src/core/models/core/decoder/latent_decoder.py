from math import prod

import torch
from torch import nn

from .base_decoder import BaseDecoder


def _latent_projection(input_dim: int, channels: int, image_size: tuple[int, int], stride: int):
    if len(image_size) != 2 or any(size < 1 or size % stride for size in image_size):
        raise ValueError(f"The decoder image size must be positive and divisible by {stride}.")
    shape = (channels, *(size // stride for size in image_size))
    return nn.Sequential(nn.Linear(input_dim, prod(shape)), nn.Unflatten(1, shape))


class ConvLatentDecoder(nn.Module):
    """Project a latent vector to an image using transposed convolutions."""

    def __init__(
        self,
        input_dim: int,
        output_channels: int,
        image_size: tuple[int, int],
        channels: tuple[int, ...] = (128, 64, 32),
    ):
        super().__init__()
        if not channels or any(count < 1 for count in channels):
            raise ValueError("The convolutional decoder needs positive channel widths.")

        self.projection = _latent_projection(input_dim, channels[0], image_size, 2 ** len(channels))
        layers = []
        for in_channels, out_channels in zip(channels[:-1], channels[1:]):
            layers.extend([
                nn.ConvTranspose2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1),
                nn.GELU(),
            ])
        layers.append(
            nn.ConvTranspose2d(channels[-1], output_channels, kernel_size=4, stride=2, padding=1)
        )
        self.upsample = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.upsample(self.projection(z))


class UNetLatentDecoder(nn.Module):
    """Adapt a U-Net decoder to reconstruct images from latent vectors."""

    def __init__(
        self,
        decoder: BaseDecoder,
        input_dim: int,
        output_channels: int,
        image_size: tuple[int, int],
        feature_channels: list[int],
        feature_strides: list[int],
    ):
        super().__init__()
        self.decoder = decoder
        self.projection = _latent_projection(
            input_dim, feature_channels[-1], image_size, feature_strides[-1]
        )
        self.num_skips = len(feature_channels) - 1
        self.image_head = nn.Conv2d(decoder.out_channels, output_channels, kernel_size=1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        features = [None] * self.num_skips + [self.projection(z)]
        return self.image_head(self.decoder(features, skip_connections=False))
