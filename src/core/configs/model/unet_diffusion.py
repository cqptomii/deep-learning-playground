from dataclasses import dataclass

from .base import ModelConfig


@dataclass
class DiffusionUNetModelConfig(ModelConfig):
    name: str = "diffusion_unet"
    type: str = "diffusion_unet"
    dim: int = 3
    dim_multipliers: tuple[int, ...] | list[int] = (1, 2, 4, 8)
    channels: int = 3
    with_time_emb: bool = True
    with_attn: bool = True
    convnext_mult: int = 2
    num_classes: int | None = None
