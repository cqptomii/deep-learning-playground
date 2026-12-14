from .base import CallbackConfig


class GenerativeExampleConfig(CallbackConfig):
    """Settings for validation input and reconstruction examples."""

    name: str = "vae_examples"
    save_dir: str = "examples"
    example_amount: int = 5
    frequency: int = 1
    mean: tuple[float, ...] | None = None
    std: tuple[float, ...] | None = None
    save_on_test: bool = False
