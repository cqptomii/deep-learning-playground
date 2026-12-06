import torch
from torch import nn
from torch.nn import functional as F
from einops import rearrange


class SpatialAttention(nn.Module):
    
    def __init__(self, dim: int, heads: int = 8, dim_head: int = 32):
        """Constructor of the attention block

        Args:
            dim (int): The dimension of the input tensor.
            heads (int, optional): The amount of attention heads. Defaults to 8.
            dim_head (int, optional): The dimension of each attention head. Defaults to 32.
        """
        super().__init__()
        
        #self.scale = dim_head ** -0.5
        self.heads = heads
        
        hidden_dim = dim_head * heads
        
        ## Create the QKV projection layer
        self.to_qkv = nn.Linear(dim, hidden_dim * 3, bias=False)
        ## Create the output projection layer
        self.to_out = nn.Linear(hidden_dim, dim)
        
    def forward(self, x):
        """Forward method of the attention block

        Args:
            x (torch.Tensor): The input tensor of shape (batch_size, seq_len, dim).

        Returns:
            torch.Tensor: The output tensor after applying attention.
        """
        
        b, channels, h_channel, w_channel = x.shape
        
        ## Divide the input tensor into query, key, and value tensors
        qkv = self.to_qkv(x).chunk(3, dim=1)
        
        ## Reshape the query, key, and value tensors for multi-head attention
        q, k, v = map(
            lambda t: rearrange(t, "b (h c) x y -> b h c (x y)", h=self.heads).contiguous(), qkv
        )
        
        ## Compute the attention scores using scaled dot-product attention
        #q = q * self.scale
        #sim = torch.einsum("b h d i, b h d j -> b h i j", q, k)
        ## Substract the maximum value from the attention scores for numerical stability
        #sim = sim - sim.amax(dim=-1, keepdim=True).detach()
        #attn = sim.softmax(dim=-1)
        ## Compute the output tensor by applying the attention scores to the value tensor
        #out = torch.einsum("b h i j, b h d j -> b h i d", attn, v)
        
        ## Perform scaled dot-product attention
        ## Use the built-in PyTorch function for scaled dot-product attention for efficiency and simplicity
        out = F.scaled_dot_product_attention(q, k, v)
        
        ## Reshape the output tensor back to the original shape
        out = rearrange(out, "b h (x y) d -> b (h d) x y", x=h_channel, y=w_channel)
        
        return self.to_out(out)
        
        