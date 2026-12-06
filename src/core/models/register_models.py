from core.models.diffusion.unet import DiffusionUNet

from ..configs.model import (
    CustomModelConfig,
    DiffusionUNetModelConfig,
    TorchvisionModelConfig,
    UNetModelConfig,
)

from .model_registry import MODEL_REGISTRY, ModelRegistry
from .model_zoo import ModelZoo
from .diffusion import UnetDiffusion
from .segmentation.unet.builder import UNetBuilder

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
        in_channels=config.in_channels,
        out_channels=config.out_channels,
        base_channels=config.base_channels,
        channel_multipliers=config.channel_multipliers,
        time_embedding_dim=config.time_embedding_dim,
    )


def register_models() -> None:
    """Register the ``torchvision``, ``custom`` and U-Net model sources.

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
    ModelRegistry.register(
        "diffusion_unet",
        DiffusionUNetModelConfig,
        build_diffusion_unet,
    )
    _REGISTERED = True
