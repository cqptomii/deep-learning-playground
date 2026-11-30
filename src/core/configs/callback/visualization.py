from typing import Any

from pydantic import Field

from .base import CallbackConfig


class VisualizationCallbackConfig(CallbackConfig):
    name: str = "visualization_callback"
    visualizers: list[Any] = Field(default_factory=list)
    frequency: int = 1
    save_path: str | None = None
