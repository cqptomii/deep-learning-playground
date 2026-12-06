import torch
from torch import nn
from einops import rearrange


class SpatialLinearAttention(nn.Module):
    
    def __init__(self, dim: int, heads: int = 8, dim_head: int = 32):
        """Constructor of the linear attention block

        Args:
            dim (int): The dimension of the input tensor.
            heads (int, optional): The amount of attention heads. Defaults to 8.
            dim_head (int, optional): The dimension of each attention head. Defaults to 32.
        """
        super().__init__()
        
        self.scale = dim_head ** -0.5
        self.heads = heads
        hidden_dim = dim_head * heads
        
        ## Create the QKV projection layer
        self.to_qkv = nn.Conv2d(dim, hidden_dim * 3, 1, bias=False)
        ## Create the output projection layer
        self.to_out = nn.Sequential(
            nn.Conv2d(hidden_dim, dim, 1), 
            nn.GroupNorm(1, dim)
        )
        
        
    def forward(self, x):
        """Forward method of the linear attention block

        Args:
            x (torch.Tensor): The input tensor of shape (batch_size, seq_len, dim).

        Returns:
            torch.Tensor: The output tensor after applying linear attention.
        """
        
        ## Batch size, number of channels, height, and width of the input tensor
        _, _, h_channel, w_channel = x.shape
        
        ## Divide the input tensor into query, key, and value tensors
        qkv = self.to_qkv(x).chunk(3, dim=1)
        
        ## Reshape the query, key and value for multi-head attention
        q, k, v = map(
            lambda t: rearrange(t, "b (heads c) x y -> b heads c (x y)", heads=self.heads).contiguous(), qkv
        )
        
        ## Apply softmax to the query and key tensors along the appropriate dimensions
        q = q.softmax(dim=-2)
        k = k.softmax(dim=-1)
        
        q = q * self.scale
        ## Compute the similarity between the query and key tensors
        context = torch.einsum("b h d n, b h e n -> b h d e", k, v)
        
        ## Compute Q_(n,d) * context
        out = torch.einsum("b h d e, b h d n -> b h e n", context, q)
        
        ## Reshape the output tensor to have the same shape as the input tensor
        out = rearrange(out, "b h c (x y) -> b (h c) x y", h=self.heads, x=h_channel, y=w_channel)
        return self.to_out(out)