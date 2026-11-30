import torch
from torch import nn

from ....core.decoder.base_decoder import BaseDecoder


class UNetDecoder(BaseDecoder):
    """Mirror the encoder, with one block at each of its resolutions.

    ``feature_channels`` runs from the shallowest map to the bottleneck. The
    scratch encoder therefore produces four decoder blocks:

    - ``16×16``: two ``3×3`` convolutions, ``512 → 512 → 512``
    - ``32×32``: transposed ``2×2``, skip, two ``3×3``, ``256 → 256``
    - ``64×64``: transposed ``2×2``, skip, two ``3×3``, ``128 → 128``
    - ``128×128``: transposed ``2×2``, skip, two ``3×3``, ``64 → 64``

    A skip is concatenated on every block above the bottleneck. When the
    shallowest encoder map is coarser than the input, as with ResNet-50 at
    stride 4, the same transposed block continues without a skip until the
    stride is 1.
    """

    def __init__(
        self,
        feature_channels: list[int] | None = None,
        feature_strides: list[int] | None = None,
    ):
        super().__init__()
        channels = [int(count) for count in (feature_channels or [64, 128, 256, 512])]
        if len(channels) < 2 or any(count < 1 for count in channels):
            raise ValueError(
                "The UNet decoder needs at least two positive feature widths. "
                f"Got {feature_channels!r}."
            )
        strides = _strides(feature_strides, len(channels))

        self.center = self._convolution(channels[-1], channels[-1])
        self.upsamples = nn.ModuleList()
        self.skip_convs = nn.ModuleList()
        self.plain_convs = nn.ModuleList()
        for in_channels, skip_channels in zip(channels[:0:-1], channels[-2::-1]):
            self.upsamples.append(
                nn.ConvTranspose2d(in_channels, skip_channels, kernel_size=2, stride=2)
            )
            self.skip_convs.append(self._convolution(skip_channels * 2, skip_channels))
            self.plain_convs.append(self._convolution(skip_channels, skip_channels))

        self.extra_upsamples = nn.ModuleList()
        self.extra_convs = nn.ModuleList()
        width = channels[0]
        stride = strides[0]
        while stride > 1:
            if stride % 2 != 0 or width % 2 != 0:
                raise ValueError(
                    "Each remaining stride and width must be divisible by 2. "
                    f"Got stride {stride} and {width} channels."
                )
            width //= 2
            stride //= 2
            self.extra_upsamples.append(
                nn.ConvTranspose2d(width * 2, width, kernel_size=2, stride=2)
            )
            self.extra_convs.append(self._convolution(width, width))

        self._out_channels = width

    @staticmethod
    def _convolution(in_channels: int, out_channels: int) -> nn.Sequential:
        """Build the two convolutions used by one decoder block.

        Args:
            in_channels (int): Channels entering the block.
            out_channels (int): Channels written for this resolution.

        Returns:
            torch.nn.Sequential: Two padded ``3×3`` convolutions, each followed by ReLU.
        """
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

    @property
    def out_channels(self) -> int:
        """Return the channel count of the decoded feature map.

        Returns:
            int: Channels of the full-resolution decoder block.
        """
        return self._out_channels

    def forward(self, features, skip_connections=True):
        """Decode one feature map per encoder resolution.

        Args:
            features (list[Tensor]): Encoder maps from the shallowest to the bottleneck.
            skip_connections (bool): Concatenate the encoder skips when True.

        Returns:
            Tensor: The decoded feature map.

        Raises:
            ValueError: If the encoder did not provide one map per decoder block.
        """
        if len(features) != len(self.upsamples) + 1:
            raise ValueError(
                "The encoder must provide one feature map per decoder block. "
                f"Got {len(features)} maps for {len(self.upsamples) + 1} blocks."
            )

        decoded = self.center(features[-1])
        skips = features[:-1][::-1]
        for upsample, skip_conv, plain_conv, skip in zip(
            self.upsamples,
            self.skip_convs,
            self.plain_convs,
            skips,
        ):
            decoded = upsample(decoded)
            if skip_connections and skip is not None:
                if decoded.shape[-2:] != skip.shape[-2:]:
                    decoded = torch.nn.functional.interpolate(
                        decoded,
                        size=skip.shape[-2:],
                        mode="bilinear",
                        align_corners=False,
                    )
                decoded = torch.cat([decoded, skip], dim=1)
                decoded = skip_conv(decoded)
            else:
                decoded = plain_conv(decoded)

        for upsample, convolution in zip(self.extra_upsamples, self.extra_convs):
            decoded = convolution(upsample(decoded))
        return decoded


def _strides(feature_strides: list[int] | None, count: int) -> list[int]:
    """Return one positive stride per encoder level, shallowest first."""
    if feature_strides is None:
        return [1] * count
    strides = [int(stride) for stride in feature_strides]
    if len(strides) != count or any(stride < 1 for stride in strides):
        raise ValueError(
            "feature_strides must contain one positive stride per feature map. "
            f"Got {feature_strides!r} for {count} maps."
        )
    return strides
