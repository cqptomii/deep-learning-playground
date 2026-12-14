import torch
from torch import nn
from torch.nn import functional as F

class Discriminator(nn.Module):

    def __init__(self,
        in_channels: int = 3,
        base_channels: int = 64,
        num_classes: int | None = None,
    ):
        super().__init__()

        if num_classes is not None and num_classes < 1:
            raise ValueError("num_classes must be at least 1.")
        self.num_classes = num_classes
        c = base_channels

        self.network = nn.Sequential(
            # (B, 3, 32, 32)
            nn.Conv2d(
                in_channels + (num_classes or 0), c,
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

    def forward(self, x: torch.Tensor, class_labels: torch.Tensor | None = None):
        
        if self.num_classes is not None:
            ## Check if class_labels is provided and has the correct shape
            if class_labels is None or class_labels.shape != (x.shape[0],):
                raise ValueError("Class-conditioned GAN requires one label per image.")
            
            ## Create one-hot encoded class maps and concatenate with input images
            class_maps = F.one_hot(class_labels, num_classes=self.num_classes)
            class_maps = class_maps.to(dtype=x.dtype)[:, :, None, None]
            class_maps = class_maps.expand(-1, -1, x.shape[2], x.shape[3])
            
            x = torch.cat((x, class_maps), dim=1)
        
        elif class_labels is not None:
            raise ValueError("Set num_classes on the discriminator to use class labels.")
        
        return self.network(x).flatten(1)