import torch, math
from torch import nn


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, embedding_dim: int, base: float = 10000.0):
        """Initialize the Time embedding with the dimension of the embedding vector.

        Args:
            embedding_dim (int): The dimension of the time embedding vector.
        """
        super().__init__()

        if embedding_dim < 4 or embedding_dim % 2 != 0:
            raise ValueError("embedding_dim must be even and >= 4")

        if base <= 1.0:
            raise ValueError("base must be greater than 1")

        self.embedding_dim = embedding_dim
        self.base = base
    
        half_dim = embedding_dim // 2
        
        frequencies = torch.exp(
            -math.log(base) * torch.arange(half_dim) / (half_dim - 1)
        )
        
        self.register_buffer("frequencies", frequencies)

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        """Function to create the embedding and passthrough it

        Args:
            timesteps (torch.Tensor): The timesteps to be embedded.

        Returns:
            torch.Tensor: The time embedding.
        """
        
        phases = timesteps.float().unsqueeze(1) * self.frequencies.unsqueeze(0)
        
        return torch.cat(
            (phases.sin(), phases.cos()), 
            dim=-1
        )