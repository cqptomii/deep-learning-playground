"""Feature-map descriptions used to turn a backbone into an encoder."""


_RESNET_NODES = {
    "layer1": "layer1",
    "layer2": "layer2",
    "layer3": "layer3",
    "layer4": "layer4",
}
_RESNET_STRIDES = [4, 8, 16, 32]
_BASIC_RESNET_CHANNELS = [64, 128, 256, 512]
_BOTTLENECK_RESNET_CHANNELS = [256, 512, 1024, 2048]

_ENCODER_METADATA = {
    "resnet18": {
        "return_nodes": _RESNET_NODES,
        "feature_channels": _BASIC_RESNET_CHANNELS,
        "feature_strides": _RESNET_STRIDES,
    },
    "resnet34": {
        "return_nodes": _RESNET_NODES,
        "feature_channels": _BASIC_RESNET_CHANNELS,
        "feature_strides": _RESNET_STRIDES,
    },
    "resnet50": {
        "return_nodes": _RESNET_NODES,
        "feature_channels": _BOTTLENECK_RESNET_CHANNELS,
        "feature_strides": _RESNET_STRIDES,
    },
    "resnet101": {
        "return_nodes": _RESNET_NODES,
        "feature_channels": _BOTTLENECK_RESNET_CHANNELS,
        "feature_strides": _RESNET_STRIDES,
    },
    "resnet152": {
        "return_nodes": _RESNET_NODES,
        "feature_channels": _BOTTLENECK_RESNET_CHANNELS,
        "feature_strides": _RESNET_STRIDES,
    },
}


def get_encoder_metadata(name: str) -> dict:
    """Return the feature nodes, channels and strides of a known backbone.

    Args:
        name (str): Backbone name, for example ``resnet34`` or ``resnet50``.

    Returns:
        dict: ``return_nodes``, ``feature_channels`` and ``feature_strides``
        for ``PretrainedEncoder``.

    Raises:
        ValueError: If the backbone has no registered description.
    """
    metadata = _ENCODER_METADATA.get(str(name).strip().lower())
    if metadata is None:
        available = ", ".join(sorted(_ENCODER_METADATA))
        raise ValueError(
            f"No encoder metadata for {name!r}. Known backbones: {available}."
        )
    return {
        "return_nodes": dict(metadata["return_nodes"]),
        "feature_channels": list(metadata["feature_channels"]),
        "feature_strides": list(metadata["feature_strides"]),
    }
