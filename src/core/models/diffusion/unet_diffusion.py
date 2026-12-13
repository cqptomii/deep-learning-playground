from functools import partial
import torch
from torch import nn
from torch.nn import functional as F
from .conv_next_diffusion import ConvNextBlock
from ..core.blocks.embeddings import TimeEmbedding
from ..core.blocks.residual_attention import ResidualAttentionBlock


class UnetDiffusion(nn.Module):
    """Predict image noise with optional timestep and class conditioning."""

    def __init__(
        self,
        dim : int = 3,
        dim_multipliers: tuple[int, ...] | list[int] = (1, 2, 4, 8),
        channels : int = 3,
        with_time_emb : bool = True,
        with_attn : bool = True,
        convnext_mult : int = 2,
        num_classes: int | None = None,
    ):
        super().__init__()
        
        self.channels = channels
        
        self.init_dim = dim // 3 * 2
        
        ## Calculate the dim for each layer based on the multipliers
        dims = [self.init_dim * m for m in dim_multipliers]
        in_out_dims = list(zip(dims[:-1], dims[1:]))
        self.init_conv = nn.Conv2d(channels, dims[0], kernel_size=7, padding=3)
            
        block_class = partial(ConvNextBlock, mult=convnext_mult)
        
        ## Create the time embedding layer if required
        embedding_dim = dim * 4
        if with_time_emb:
            self.time_dim = embedding_dim
            self.time_embedding = TimeEmbedding(self.time_dim, self.time_dim)
        else:
            self.time_embedding = None
            self.time_dim = None

        if num_classes is not None and num_classes < 1:
            raise ValueError("num_classes must be at least 1.")
        
        ## Create the class embedding layer if required
        self.class_embedding = (
            nn.Embedding(num_classes, embedding_dim) if num_classes is not None else None
        )
        
        ## The dimension of the conditioning vector
        condition_dim = embedding_dim if with_time_emb or num_classes is not None else None
            
        ## Create the encoder and decoder blocks
        self.encoder = nn.ModuleList([])
        self.decoder = nn.ModuleList([])
        num_blocks = len(in_out_dims)
        
        for ind, (dim_in, dim_out) in enumerate(in_out_dims):
            is_last = (ind >= num_blocks - 1)
            
            self.encoder.append(
                nn.ModuleList(
                    [
                        ## Encoder blocks
                        block_class(dim_in, dim_out, time_emb_dim=condition_dim),
                        block_class(dim_out, dim_out, time_emb_dim=condition_dim),
                        ## Attention block
                        ResidualAttentionBlock(dim_out, linear=True) if with_attn else nn.Identity(),
                        ## Downsample
                        nn.Conv2d(dim_out, dim_out, 4, 2, 1) if not is_last else nn.Identity(),
                    ]
                )
            )
        
        
        mid_dim = dims[-1]
        self.mid_block1 = block_class(mid_dim, mid_dim, time_emb_dim=condition_dim)
        self.mid_attn = ResidualAttentionBlock(mid_dim) if with_attn else nn.Identity()
        self.mid_block2 = block_class(mid_dim, mid_dim, time_emb_dim=condition_dim)
        
        ## Create the decoder blocks
        for ind, (dim_in, dim_out) in enumerate(reversed(in_out_dims)):
            is_last = (ind >= num_blocks - 1)
            
            self.decoder.append(
                nn.ModuleList(
                    [
                        ## Decoder blocks
                        block_class(dim_out * 2, dim_in, time_emb_dim=condition_dim),
                        block_class(dim_in, dim_in, time_emb_dim=condition_dim),
                        ## Attention block
                        ResidualAttentionBlock(dim_in, linear=True) if with_attn else nn.Identity(),
                        ## Upsample
                        nn.ConvTranspose2d(dim_in, dim_in, 4, 2, 1) if not is_last else nn.Identity()
                    ]
                )
            )
            
        self.final_conv = nn.Sequential(
            block_class(dims[0], dim), nn.Conv2d(dim, channels, 1)
        )
        
    def forward(
        self,
        x: torch.Tensor,
        timesteps: torch.Tensor,
        class_labels: torch.Tensor | None = None,
    ) -> torch.Tensor:
        
        x = self.init_conv(x)
        
        t = self.time_embedding(timesteps) if self.time_embedding is not None else None
        if self.class_embedding is not None:
            if class_labels is None or class_labels.shape != (x.shape[0],):
                raise ValueError("Class-conditioned diffusion requires one label per image.")
            # Label -1 selects the unconditional branch of classifier-free guidance.
            unconditional = class_labels == -1
            
            class_condition = self.class_embedding(class_labels.masked_fill(unconditional, 0))
            class_condition = class_condition.masked_fill(unconditional[:, None], 0)
            t = class_condition if t is None else t + class_condition
        
        elif class_labels is not None:
            raise ValueError("Set num_classes on the diffusion U-Net to use class labels.")
        
        ## Skip connections for the encoder
        h = []
        
        ## Encoder blocks
        for block1, block2, attn,  downsample in self.encoder:
            x = block1(x, t)
            x = block2(x, t)
            x = attn(x)
            ## Store the output for skip connections
            h.append(x)
            x = downsample(x)
    
        ## Middle blocks
        x = self.mid_block1(x, t)
        x = self.mid_attn(x)
        x = self.mid_block2(x, t)
        
        ## Decoder blocks
        for block1, block2, attn,  upsample in self.decoder:
            ## Concatenate the skip connection
            x = torch.cat((x, h.pop()), dim=1)
            x = block1(x, t)
            x = block2(x, t)
            x = attn(x)
            x = upsample(x)
        
        x = self.final_conv(x)
        
        return x

    @property
    def model_name(self):
        """Property to get the model name

        Returns:
            str: The name of the model
        """
        return self.__class__.__name__