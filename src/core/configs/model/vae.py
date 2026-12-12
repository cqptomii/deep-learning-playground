from dataclasses import dataclass, field

from .base import ModelConfig


@dataclass
class VAEModelConfig(ModelConfig):
    name: str = "vae"
    type: str = "vae"
    encoder: dict = field(default_factory=lambda: {"type": "unet"})
    decoder: dict = field(default_factory=lambda: {"type": "conv"})
    image_size: tuple[int, int] = (32, 32)
    channels: int = 3
    latent_dim: int = 32
    class_embedding_dim: int = 16
    class_names: tuple[str, ...] = ()
