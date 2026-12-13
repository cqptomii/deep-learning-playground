import torch
from torch import nn


class DCGenerator(torch.nn.Module):
    def __init__(self, 
                latent_dim: int = 128, 
                base_channels: int = 64,
                image_shape: tuple = (3, 32, 32)
    ):
        super(DCGenerator, self).__init__()
        self.latent_dim = latent_dim

        c = base_channels

        self.model = torch.nn.Sequential(
            ## First Layer : (128, 1, 1) -> (c*4, 4, 4)
            nn.ConvTranspose2d(latent_dim, c * 4,kernel_size=4, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(c * 4),
            nn.ReLU(inplace=True),
            
            ## Second Layer : (c*4, 4, 4) -> (c*2, 8, 8)
            nn.ConvTranspose2d(c * 4, c * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c * 2),
            nn.ReLU(inplace=True),
            
            ## Third Layer : (c*2, 8, 8) -> (c, 16, 16)
            nn.ConvTranspose2d(c * 2, c, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
            
            ## Fourth Layer : (c, 16, 16) -> image_shape
            nn.ConvTranspose2d(c, image_shape[0], kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(image_shape[0]),
            nn.Tanh()
        )

    def forward(self, z: torch.Tensor):
        """Forward method of the generator network

        Args:
            z (torch.Tensor): The latent vector of shape (batch_size, latent_dim).

        Returns:
            _type_: The generated image tensor of shape (batch_size, channels, height, width).
        """
        z = z.reshape(z.shape[0], self.latent_dim, 1, 1)
        
        return self.model(z)