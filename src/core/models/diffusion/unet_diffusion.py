from functools import partial
import torch
from torch import nn
from torch.nn import functional as F
from .conv_next_diffusion import ConvNextBlock
from ..core.blocks.embeddings import TimeEmbedding

class UnetDiffusion(nn.Module):
    """A timestep-conditioned U-Net that predicts the noise in an image."""

    def __init__(
        self,
        dim : int = 3,
        dim_multipliers: tuple[int, ...] | list[int] = (1, 2, 4, 8),
        channels : int = 3,
        with_time_emb : bool = True,
        convnext_mult : int = 2
    ):
        super().__init__()
        
        self.channels = channels
        
        self.init_dim = dim // 3 * 2
        self.init_conv = nn.Conv2d(dim, self.init_dim, kernel_size=7, padding=3)
        
        ## Calculate the dim for each layer based on the multipliers
        dims = [self.init_dim * m for m in dim_multipliers]
        in_out_dims = list(zip(dims[:-1], dims[1:]))
            
        block_class = partial(ConvNextBlock, mult=convnext_mult)
        
        ## Create the time embedding layer if required
        if with_time_emb:
            self.time_dim = dim * 4
            self.time_embedding = TimeEmbedding(self.time_dim, dim)
        else:
            self.time_embedding = None
            self.time_dim = None
            
        ## Create the encoder and decoder blocks
        self.encoder = nn.ModuleList([])
        self.decoder = nn.ModuleList([])
        num_blocks = len(in_out_dims)
        
        for ind, (dim_in, dim_out) in enumerate(in_out_dims):
            is_last = (ind >= num_blocks - 1)
            
            self.encoder.append(
                nn.ModuleList(
                    [
                        block_class(dim_in, dim_out, time_emb_dim=self.time_dim),
                        block_class(dim_out, dim_out, time_emb_dim=self.time_dim),
                        nn.Conv2d(dim_out, dim_out, 4, 2, 1) if not is_last else nn.Identity()   
                    ]
                )
            )
        
        
        mid_dim = dims[-1]
        self.mid_block1 = block_class(mid_dim, mid_dim, time_emb_dim=self.time_dim)
        self.mid_block2 = block_class(mid_dim, mid_dim, time_emb_dim=self.time_dim)
        
        ## Create the decoder blocks
        for ind, (dim_in, dim_out) in enumerate(reversed(in_out_dims)):
            is_last = (ind >= num_blocks - 1)
            
            self.decoder.append(
                nn.ModuleList(
                    [
                        block_class(dim_out * 2, dim_in, time_emb_dim=self.time_dim),
                        block_class(dim_in, dim_in, time_emb_dim=self.time_dim),
                        nn.ConvTranspose2d(dim_in, dim_in, 4, 2, 1) if not is_last else nn.Identity()
                    ]
                )
            )
            
        out_dim = channels
        self.final_conv = nn.Sequential(
            block_class(dim, dim), nn.Conv2d(dim, out_dim, 1)
        )
        


    def forward(self, x: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        
        x = self.init_conv(x)
        
        t = self.time_embedding(timesteps) if self.time_embedding is not None else None
        
        ## Skip connections for the encoder
        h = []
        
        ## Encoder blocks
        for block1, block2, downsample in self.encoder:
            x = block1(x, t)
            x = block2(x, t)
            ## Store the output for skip connections
            h.append(x)
            x = downsample(x)
    
        ## Middle blocks
        x = self.mid_block1(x, t)
        x = self.mid_block2(x, t)
        
        ## Decoder blocks
        for block1, block2, upsample in self.decoder:
            ## Concatenate the skip connection
            x = torch.cat((x, h.pop()), dim=1)
            x = block1(x, t)
            x = block2(x, t)
            x = upsample(x)
        
        x = self.final_conv(x)
        
        return x
