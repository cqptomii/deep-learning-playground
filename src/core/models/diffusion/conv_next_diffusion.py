import torch
from torch import nn


class ConvNextBlock(nn.Module):
    """
    ConvNeXt-inspired block with optional time conditioning
    for diffusion models.

    Inspired by:
    https://arxiv.org/abs/2201.03545
    https://huggingface.co/blog/annotated-diffusion
    """

    def __init__(self, input_dim: int, output_dim: int, mult: int = 2, norm: bool = True, time_emb_dim: int | None = None):
        super().__init__()

        hidden_dim = output_dim * mult

        ## Temporal projection
        self.time_mlp = (
            nn.Sequential(nn.GELU(), nn.Linear(time_emb_dim, input_dim))
            if time_emb_dim is not None
            else None
        )

        # Spatial feature extraction
        self.ds_conv = nn.Conv2d(
            input_dim,
            input_dim,
            kernel_size=7,
            padding=3,
            groups=input_dim
        )

        # Feature transformation
        self.net = nn.Sequential(
            nn.GroupNorm(1, input_dim) if norm else nn.Identity(),
            nn.Conv2d(
                input_dim,
                hidden_dim,
                kernel_size=3,
                padding=1
            ),
            nn.GELU(),
            nn.GroupNorm(1, hidden_dim),
            nn.Conv2d(
                hidden_dim,
                output_dim,
                kernel_size=3,
                padding=1
            )
        )

        # Residual projection
        self.res_conv = (
            nn.Conv2d(input_dim, output_dim, kernel_size=1)
            if input_dim != output_dim
            else nn.Identity()
        )

    def forward(
        self,
        x: torch.Tensor,
        time_embedding: torch.Tensor | None = None
    ) -> torch.Tensor:

        h = self.ds_conv(x)

        if self.time_mlp is not None:

            if time_embedding is None:
                raise ValueError(
                    "Time embedding must be passed in."
                )

            time_emb = self.time_mlp(time_embedding)

            h = h + time_emb[:, :, None, None]

        h = self.net(h)

        return h + self.res_conv(x)
