import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, field_validator


class DatasetConfig(BaseModel):
    """Parameters ``DatasetBuilder`` needs to construct one dataset.

    ``root`` accepts a string or any path-like object and is stored as a
    ``pathlib.Path``. Batch size, splits and transforms belong to the
    pipeline configuration ``core.configs.dataset.base.DatasetConfig``.
    """

    model_config = ConfigDict(extra="forbid")

    root: Path

    @field_validator("root", mode="before")
    @classmethod
    def _normalize_root(cls, value: Any) -> Path:
        if isinstance(value, str):
            if not value.strip():
                raise ValueError("root must be a non-empty path.")
            return Path(value)

        if isinstance(value, os.PathLike):
            return Path(value)

        raise ValueError(
            "root must be a non-empty path string or a pathlib.Path. "
            f"Got {value!r}."
        )
