from torch import nn
import torch
from .conv import ConvBlock2D
from .embeddings import TimeEmbedding

class TimeResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, time_dim: int):
        """Initialize the residual block with time embedidng composed of 2 convolutions and one skip connection

        Args:
            in_channels (int): The number of input channels for the convolutional layers.
            out_channels (int): The number of output channels for the convolutional layers.
            time_dim (int): The dimension of the time embedding vector.
        """
        super().__init__()
        
        ## Define the convolutional blocks and time projection layer$
        self.conv1 = ConvBlock2D(in_channels, out_channels, kernel_size=3, stride=1, padding=1, activation=nn.SiLU())
        self.conv2 = ConvBlock2D(out_channels, out_channels, kernel_size=3, stride=1, padding=1, activation=nn.SiLU())
        
        ## The dimension of the time embedding is projected to match the number of output channels of the convolutional layers. 
        self.time_projection = TimeEmbedding(embedding_dim=time_dim, time_dim=out_channels)
        
        self.residual = (
            ConvBlock2D(in_channels, out_channels, kernel_size=1, stride=1, padding=0)
            if in_channels != out_channels
            else nn.Identity()
        )
        

    def forward(self, x: torch.Tensor, time_embedding: torch.Tensor) -> torch.Tensor:
        """Forward method to get the output of the residual block

        Args:
            x (torch.Tensor): Input tensor to the residual block

        Returns:
            torch.Tensor : Output tensor from the residual block
        """
        h = self.conv1(x)
        time_emb = self.time_projection(time_embedding)
        h = h + time_emb[:, :, None, None]  # Add time embedding to the feature map
        h = self.conv2(h)
        
        return h + self.residual(x)