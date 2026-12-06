import torch
from torch import nn
from .spatial_attention import SpatialAttention
from .spatial_linear_attention import SpatialLinearAttention

class ResidualAttentionBlock(nn.Module):
    
    def __init__(self, dim: int, heads: int = 8, dim_head: int = 32, linear : bool = False):
        """Constructor of the residual attention block

        Args:
            dim (int): The dimension of the input tensor.
            heads (int, optional): The amount of attention heads. Defaults to 8.
            dim_head (int, optional): The dimension of each attention head. Defaults to 32.
            linear (bool, optional): Whether to use linear attention or not. Defaults to False.
        """
        super().__init__()
        
        ## Attentio class
        self.attention_class = SpatialLinearAttention if linear else SpatialAttention
        
        ## Create the attention layer
        self.attention = self.attention_class(dim, heads=heads, dim_head=dim_head)
        
        ## Create the normalization layer
        self.norm = nn.GroupNorm(num_groups=1, num_channels=dim)
        
    def forward(self, x):
        """Method to perform the forward pass of the residual attention block

        Args:
            x (_type_): The input tensor of shape (batch_size, channels, height, width).
        """
        return x + self.attention(self.norm(x))