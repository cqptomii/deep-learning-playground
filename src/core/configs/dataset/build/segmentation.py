from numbers import Integral
from typing import Any, Literal

from pydantic import field_validator, model_validator

from .base import DatasetConfig


def _parse_color(color: Any) -> tuple[int, int, int]:
    """Return an RGB triplet of integers in the range 0-255."""
    if isinstance(color, str):
        text = color.strip()
        if len(text) >= 2 and text[0] in "([{" and text[-1] in ")]}":
            text = text[1:-1]
        components: list[Any] = [part.strip() for part in text.split(",")]
    elif isinstance(color, (tuple, list)):
        components = list(color)
    else:
        raise ValueError(
            f"Invalid RGB color {color!r}. Expected three integers between 0 and 255."
        )

    if len(components) != 3:
        raise ValueError(
            f"Invalid RGB color {color!r}. Expected three integers between 0 and 255."
        )

    parsed: list[int] = []
    for component in components:
        if isinstance(component, str):
            token = component.strip()
            if token.startswith("+"):
                token = token[1:]
            if not token.isdigit():
                raise ValueError(
                    f"Invalid RGB component {component!r}. "
                    "Components must be integers between 0 and 255."
                )
            component = int(token)

        if isinstance(component, bool) or not isinstance(component, Integral):
            raise ValueError(
                f"Invalid RGB component {component!r}. "
                "Components must be integers between 0 and 255."
            )

        value = int(component)
        if not 0 <= value <= 255:
            raise ValueError(
                f"Invalid RGB component {value}. Components must be between 0 and 255."
            )
        parsed.append(value)

    return (parsed[0], parsed[1], parsed[2])


def _parse_class_id(class_id: Any) -> int:
    """Return a non-negative integer mask id."""
    if isinstance(class_id, bool) or not isinstance(class_id, Integral):
        raise ValueError(
            f"Invalid mask id {class_id!r}. Ids must be non-negative integers."
        )

    value = int(class_id)
    if value < 0:
        raise ValueError(
            f"Invalid mask id {class_id!r}. Ids must be non-negative integers."
        )
    return value


def _normalize_color_to_id(color_to_id: Any) -> dict[tuple[int, int, int], int]:
    """Copy a color map and normalize its keys to RGB tuples."""
    if not isinstance(color_to_id, dict):
        raise ValueError(
            "color_to_id must be a dictionary mapping RGB colors to "
            f"non-negative integer ids. Got {type(color_to_id).__name__}."
        )

    normalized: dict[tuple[int, int, int], int] = {}
    for color, class_id in color_to_id.items():
        parsed_color = _parse_color(color)
        if parsed_color in normalized:
            raise ValueError(f"Duplicate RGB color in color_to_id: {parsed_color}.")
        normalized[parsed_color] = _parse_class_id(class_id)
    return normalized


class SegmentationDatasetConfig(DatasetConfig):
    """Configuration for a semantic or instance segmentation dataset."""

    annotation_type: Literal["semantic", "instance"] = "semantic"
    annotation_format: Literal["indexed_mask", "rgb_mask"] = "indexed_mask"
    image_dir: str = "images"
    mask_dir: str = "masks"
    color_to_id: dict[tuple[int, int, int], int] | None = None

    @field_validator("image_dir", "mask_dir")
    @classmethod
    def _validate_directory_name(cls, value: str, info) -> str:
        if not value.strip():
            raise ValueError(
                f"{info.field_name} must be a non-empty string. Got {value!r}."
            )
        return value

    @field_validator("color_to_id", mode="before")
    @classmethod
    def _validate_color_to_id(
        cls, value: Any
    ) -> dict[tuple[int, int, int], int] | None:
        if value is None:
            return None
        return _normalize_color_to_id(value)

    @model_validator(mode="after")
    def _require_color_map_for_rgb_masks(self) -> "SegmentationDatasetConfig":
        if self.annotation_format == "rgb_mask" and not self.color_to_id:
            raise ValueError(
                "color_to_id is required when annotation_format is 'rgb_mask'."
            )
        return self
