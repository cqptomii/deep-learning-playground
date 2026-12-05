from .sinusoidal_time_embedding import SinusoidalTimeEmbedding
import torch, math
from torch import nn

class TimeEmbedding(nn.Module):
    
    def _check_embedding(self, t : torch.Tensor ) -> None:
        """Method to check whether the embedding is invariant or not.

        Args:
            t (torch.Tensor): The timesteps to be embedded.
        """
        embeddings = self.encoder(t)

        expected_norm = math.sqrt(64 / 2)

        assert torch.allclose(
            embeddings.norm(dim=-1),
            torch.full((3,), expected_norm)
        )

    def __init__(self, embedding_dim: int, time_dim: int, base: float = 10000.0):
        """Initialize the Time embedding with the dimension of the embedding vector.

        Args:
            embedding_dim (int):   The dimension of the time embedding vector.
            time_dim (int): The dimension of the time embedding after projection.
            base (float, optional): The base for the sinusoidal time embedding. Defaults to 10000.0.
        """
        super().__init__()

        self.encoder = SinusoidalTimeEmbedding(
            embedding_dim=embedding_dim,
            base=base
        )

        self.projection = nn.Sequential(
            nn.Linear(embedding_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim)
        )

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:

        embedding = self.encoder(timesteps)

        return self.projection(embedding)