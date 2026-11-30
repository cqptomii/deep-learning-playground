from .base import CallbackConfig


class MaskExampleConfig(CallbackConfig):
    """Settings for the predicted-versus-real mask examples."""

    name: str = "mask_examples"
    save_dir: str = "examples"
    num_examples: int = 4
    frequency: int = 1
    error_map: bool = True
    class_names: list[str] | None = None
