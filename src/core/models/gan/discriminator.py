import torch
from torch import nn

class Discriminator(nn.Module):

    def __init__(self,
        in_channels: int = 3,
        base_channels: int = 64
    ):
        super().__init__()

        c = base_channels

        self.network = nn.Sequential(
            # (B, 3, 32, 32)
            nn.Conv2d(
                in_channels, c,
                kernel_size=4,
                stride=2,
                padding=1
            ),
            nn.LeakyReLU(0.2, inplace=True),

            # (B, 64, 16, 16)
            nn.Conv2d(
                c, c * 2,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(c * 2),
            nn.LeakyReLU(0.2, inplace=True),

            # (B, 128, 8, 8)
            nn.Conv2d(
                c * 2, c * 4,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(c * 4),
            nn.LeakyReLU(0.2, inplace=True),

            # (B, 256, 4, 4)
            nn.Conv2d(
                c * 4, 1,
                kernel_size=4,
                stride=1,
                padding=0
            )

            # (B, 1, 1, 1)
        )

    def forward(self, x: torch.Tensor):
        return self.network(x).flatten(1)