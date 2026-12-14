import torch
from torch import nn


class DCGenerator(torch.nn.Module):
    def __init__(self, 
                latent_dim: int = 128, 
                base_channels: int = 64,
                image_shape: tuple = (3, 32, 32),
                class_embedding_dim : int = 128,
                num_classes: int | None = None
    ):
        super(DCGenerator, self).__init__()
        self.latent_dim = latent_dim
        self.class_embedding_dim = class_embedding_dim
        c = base_channels


        if num_classes is not None and num_classes < 1:
            raise ValueError("num_classes must be at least 1.")
        
        ## Create the class embedding layer if required
        
        self.class_embedding = nn.Embedding(num_classes, self.class_embedding_dim) if num_classes is not None else None
        
        input_dim = latent_dim + (self.class_embedding_dim if num_classes is not None else 0)
        
        self.model = torch.nn.Sequential(
            ## First Layer : (128, 1, 1) -> (c*4, 4, 4)
            nn.ConvTranspose2d(input_dim, c * 4,kernel_size=4, stride=1, padding=0, bias=False),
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

    def forward(self, z: torch.Tensor, class_labels: torch.Tensor | None = None) -> torch.Tensor:
        """Forward method of the generator network

        Args:
            z (torch.Tensor): The latent vector of shape (batch_size, latent_dim).

        Returns:
            _type_: The generated image tensor of shape (batch_size, channels, height, width).
        """
        
        if self.class_embedding is not None:
            if class_labels is None or class_labels.shape != (z.shape[0],):
                raise ValueError("Class-conditioned GAN requires one label per image.")

            class_emb = self.class_embedding(class_labels)
            z = torch.cat([z, class_emb], dim=1)
            
        elif class_labels is not None:
            raise ValueError("Set num_classes on the generator to use class labels.")
        
        z = z[:, :, None, None]
        
        
        
        return self.model(z)