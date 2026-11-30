from .base_builder import BaseBuilder
from ..core.encoder import PretrainedEncoder
from ..core.encoder.encoder_metadata import get_encoder_metadata
from ..model_zoo import ModelZoo
from ..segmentation.unet.encoder.unet_encoder import UNetEncoder


class EncoderBuilder(BaseBuilder):
    """Build an encoder from its configuration dictionary."""

    @staticmethod
    def build(config: dict):
        """Build the encoder selected by ``config["type"]``.

        Args:
            config (dict): Encoder configuration. ``pretrained`` and ``resnet``
                use a torchvision backbone. ``unet`` uses the convolutional
                UNet encoder.

        Returns:
            The constructed encoder.

        Raises:
            ValueError: If the type is unknown or the backbone cannot be resolved.
        """
        encoder_type = config["type"]

        if encoder_type in {"pretrained", "resnet"}:
            name = _backbone_name(config)
            pretrained = config.get("pretrained", encoder_type == "pretrained")
            backbone = ModelZoo.get_model(
                model_name=name,
                use_pretrained=pretrained,
                weights=config.get("weights") if pretrained else None,
            )
            return PretrainedEncoder(
                backbone=backbone,
                **get_encoder_metadata(name),
            )

        if encoder_type == "unet":
            return UNetEncoder(input_channels=config.get("input_channels", 3))

        if encoder_type == "custom":
            from ..core.encoder import CustomEncoder

            return CustomEncoder(**config["params"])

        raise ValueError(f"Unknown encoder type: {encoder_type}")


def _backbone_name(config: dict) -> str:
    """Resolve the torchvision model name from an encoder configuration.

    Args:
        config (dict): Encoder configuration. ``name``, ``model`` or ``depth``
            can identify the backbone.

    Returns:
        str: Lowercase backbone name.

    Raises:
        ValueError: If none of those fields identifies a backbone.
    """
    name = config.get("name") or config.get("model")
    if name is None and config.get("depth") is not None:
        name = f"resnet{config['depth']}"
    if not isinstance(name, str) or not name.strip():
        raise ValueError("The encoder configuration must define name, model, or depth.")
    return name.strip().lower()
