from ..configs.model import (
    CustomModelConfig,
    DCGANModelConfig,
    DiffusionUNetModelConfig,
    TorchvisionModelConfig,
    UNetModelConfig,
    VAEModelConfig,
)

from .builder.decoder_builder import DecoderBuilder
from .builder.encoder_builder import EncoderBuilder
from .core.decoder.latent_decoder import ConvLatentDecoder, UNetLatentDecoder
from .model_registry import MODEL_REGISTRY, ModelRegistry
from .model_zoo import ModelZoo
from .diffusion import UnetDiffusion
from .gan import DCGAN
from .segmentation.unet.builder import UNetBuilder
from .vae import VAE

_REGISTERED = False


def build_torchvision_model(config: TorchvisionModelConfig):
    """Build a torchvision model and replace its classifier when requested.

    Args:
        config (TorchvisionModelConfig): Validated model configuration.
            ``name`` is the torchvision architecture. When ``num_classes`` is
            set and the module has an ``fc`` layer, that layer is replaced.

    Returns:
        torch.nn.Module: The constructed model.
    """
    weight_name = None
    if config.use_pretrained:
        weight_name = config.weights.name or None

    model = ModelZoo.get_model(
        model_name=config.name,
        use_pretrained=config.use_pretrained,
        weights=weight_name,
    )
    if config.num_classes is not None and hasattr(model, "fc"):
        from torch import nn

        model.fc = nn.Linear(model.fc.in_features, config.num_classes)
    return model


def build_custom_model(config: CustomModelConfig):
    """Build a custom model from the named catalog.

    Args:
        config (CustomModelConfig): Validated configuration. ``name`` selects
            the constructor stored in ``MODEL_REGISTRY``.

    Returns:
        torch.nn.Module: The constructed model.

    Raises:
        NotImplementedError: If ``config_path`` is set.
        ValueError: If the name is unknown, has no constructor, or pretrained
            weights are requested without ``weights.weight_path``.
    """
    if config.config_path:
        raise NotImplementedError(
            "Loading a custom model from config_path is not available. "
            f"Got {config.config_path!r}."
        )

    if config.name not in MODEL_REGISTRY:
        available = ", ".join(sorted(MODEL_REGISTRY)) or "none"
        raise ValueError(
            f"Unknown custom model '{config.name}'. Available models: {available}."
        )

    model_fn, model_parameters = MODEL_REGISTRY[config.name]
    if not callable(model_fn):
        raise ValueError(
            f"Custom model '{config.name}' is registered without a constructor."
        )

    weight_path = None
    if config.use_pretrained:
        weight_path = config.weights.weight_path
        if not weight_path:
            raise ValueError(
                "weights.weight_path is required when use_pretrained is true "
                "for a custom model."
            )

    parameters = dict(model_parameters)
    parameters.update(config.parameters)
    return model_fn(
        use_pretrained=config.use_pretrained,
        weight_path=weight_path,
        **parameters,
    )


def build_unet_model(config: UNetModelConfig):
    """Build a UNet from its encoder and decoder configuration.

    Args:
        config (UNetModelConfig): Validated UNet configuration. ``encoder`` and
            ``decoder`` are built by their own builders.

    Returns:
        torch.nn.Module: The constructed segmentation model.
    """
    return UNetBuilder().build(
        {
            "encoder": config.encoder,
            "decoder": config.decoder,
            "num_classes": config.num_classes,
            "use_skip_connections": config.use_skip_connections,
        }
    )


def build_diffusion_unet(config: DiffusionUNetModelConfig):
    """Build a timestep-conditioned U-Net for noise prediction."""
    return UnetDiffusion(
        dim=config.dim,
        dim_multipliers=config.dim_multipliers,
        channels=config.channels,
        with_time_emb=config.with_time_emb,
        with_attn=config.with_attn,
        convnext_mult=config.convnext_mult,
        num_classes=config.num_classes,
    )


def build_vae_model(config: VAEModelConfig) -> VAE:
    """Assemble a VAE from the configured encoder and latent decoder."""
    encoder = EncoderBuilder.build({"input_channels": config.channels, **config.encoder})
    conditioned = config.num_classes is not None or bool(config.class_names)
    input_dim = config.latent_dim + config.class_embedding_dim if conditioned else config.latent_dim

    decoder_type = config.decoder.get("type")
    if decoder_type == "conv":
        decoder = ConvLatentDecoder(
            input_dim, config.channels, config.image_size,
            channels=config.decoder.get("channels", (128, 64, 32)),
        )
    elif decoder_type == "unet":
        decoder = UNetLatentDecoder(
            DecoderBuilder.build(config.decoder, encoder),
            input_dim,
            config.channels,
            config.image_size,
            encoder.feature_channels,
            encoder.feature_strides,
        )
    else:
        raise ValueError(f"Unknown VAE decoder type: {decoder_type!r}.")

    return VAE(
        encoder,
        decoder,
        class_names=config.class_names,
        latent_dim=config.latent_dim,
        num_classes=config.num_classes,
        class_embedding_dim=config.class_embedding_dim,
    )


def build_dcgan_model(config: DCGANModelConfig) -> DCGAN:
    """Build the generator and discriminator grouped in one DCGAN module."""
    return DCGAN(
        latent_dim=config.latent_dim,
        base_channels=config.base_channels,
        channels=config.channels,
        num_classes=config.num_classes,
        class_embedding_dim=config.class_embedding_dim,
    )


def register_models() -> None:
    """Register the built-in model sources.

    A second call does nothing.
    """
    global _REGISTERED
    if _REGISTERED:
        return

    ModelRegistry.register(
        "torchvision",
        TorchvisionModelConfig,
        build_torchvision_model,
    )
    ModelRegistry.register("custom", CustomModelConfig, build_custom_model)
    ModelRegistry.register("unet", UNetModelConfig, build_unet_model)
    ModelRegistry.register("diffusion_unet",DiffusionUNetModelConfig,build_diffusion_unet,)
    ModelRegistry.register("vae", VAEModelConfig, build_vae_model)
    ModelRegistry.register("dcgan", DCGANModelConfig, build_dcgan_model)
    
    _REGISTERED = True
