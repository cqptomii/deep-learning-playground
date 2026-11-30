from .base_builder import BaseBuilder
from ..segmentation.unet.decoder.unet_decoder import UNetDecoder


class DecoderBuilder(BaseBuilder):
    """Build a decoder from its configuration and the encoder that feeds it."""

    @staticmethod
    def build(config: dict, encoder=None):
        """Build the decoder selected by ``config["type"]``.

        Args:
            config (dict): Decoder configuration. Type ``unet`` mirrors the
                encoder resolutions and channel widths.
            encoder: Encoder that produced the skip feature maps.

        Returns:
            The constructed decoder.

        Raises:
            ValueError: If a UNet decoder is requested without an encoder.
            NotImplementedError: If the decoder type has no builder.
        """
        if config.get("type") == "unet":
            if encoder is None or not hasattr(encoder, "feature_channels"):
                raise ValueError(
                    "A UNet decoder requires the encoder that provides its feature channels."
                )
            return UNetDecoder(
                encoder.feature_channels,
                feature_strides=getattr(encoder, "feature_strides", None),
            )

        raise NotImplementedError(
            f"No decoder builder is registered for type {config.get('type')!r}."
        )
