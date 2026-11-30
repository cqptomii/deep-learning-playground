from ...builder.base_builder import BaseBuilder
from ...builder.decoder_builder import DecoderBuilder
from ...builder.encoder_builder import EncoderBuilder
from .unet import UNet


class UNetBuilder(BaseBuilder):
    """Build a UNet from an encoder configuration and a decoder configuration."""

    def build(self, config: dict) -> UNet:
        """Build the encoder, the decoder and the segmentation head.

        Args:
            config (dict): Keys ``encoder``, ``decoder``, ``num_classes`` and
                ``use_skip_connections``.

        Returns:
            UNet: The assembled segmentation model.
        """
        encoder = EncoderBuilder.build(config["encoder"])
        decoder = DecoderBuilder.build(config["decoder"], encoder=encoder)
        return UNet(
            encoder=encoder,
            decoder=decoder,
            num_classes=config["num_classes"],
            use_skip_connections=config.get("use_skip_connections", True),
        )
