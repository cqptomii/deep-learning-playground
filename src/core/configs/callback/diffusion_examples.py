from .base import CallbackConfig


class DiffusionExampleConfig(CallbackConfig):
    """Settings for generated diffusion examples."""

    name: str = "diffusion_examples"
    save_dir: str = "examples"
    example_amount: int = 5
    frequency: int = 1
    mean: tuple[float, ...] | None = None
    std: tuple[float, ...] | None = None
