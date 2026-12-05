import torch
from torch import nn
from .conv import ConvBlock2D


class ResidualBlock(nn.Module):
    
    def __init__(self, in_channels: int, out_channels: int):
        """Initialize the residual block composed of 2 convolutions and one skip connection

        Args:
            in_channels (int): The number of input channels for the convolutional layers.
            out_channels (int): The number of output channels for the convolutional layers.
        """
        super().__init__()
        
        self.conv1 = ConvBlock2D(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.conv2 = ConvBlock2D(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        
        self.residual = (
            ConvBlock2D(in_channels, out_channels, kernel_size=1, stride=1, padding=0)
            if in_channels != out_channels
            else nn.Identity()
        )
        

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward method to get the output of the residual block

        Args:
            x (torch.Tensor): Input tensor to the residual block

        Returns:
            torch.Tensor : Output tensor from the residual block
        """
        
        residual = self.residual(x)
        
        x = self.conv1(x)
        x = self.conv2(x)
        
        return x + residual
    