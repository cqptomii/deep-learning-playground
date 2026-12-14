from dataclasses import dataclass

from .base import ModelConfig


@dataclass
class DCGANModelConfig(ModelConfig):
    name: str = "dcgan"
    type: str = "dcgan"
    
    latent_dim: int = 128
    base_channels: int = 64
    channels: int = 3
    class_embedding_dim: int = 128
