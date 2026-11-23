from dataclasses import dataclass

from .base import DatasetConfig


@dataclass
class TorchvisionDatasetConfig(DatasetConfig):
    type: str = "torch_vision"
    download: bool = False
    validation_ratio: tuple[float, float] = (0.7, 0.15)
    annotation_type: str | None = None
    class_map: dict | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.annotation_type is None:
            return
        annotation_type = self.annotation_type.strip().lower()
        if annotation_type not in {"semantic", "instance"}:
            raise ValueError(
                "annotation_type must be 'semantic' or 'instance'. "
                f"Got {self.annotation_type!r}."
            )
        self.annotation_type = annotation_type
        if annotation_type == "instance" and self.class_map is not None:
            raise ValueError("class_map applies to semantic masks, not instance masks.")
