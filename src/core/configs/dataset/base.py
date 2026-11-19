from dataclasses import dataclass, field
from typing import Any


@dataclass
class DatasetSplittingConfig:
    strategy: str = "random"
    ratio: tuple[float, float, float] = (0.70, 0.15, 0.15)
    random_seed: int | None = None


@dataclass
class DatasetConfig:
    name: str = ""
    type: str = ""
    data_path: str = ""
    source: str = "external"
    batch_size: int = 32
    num_workers: int = 0
    train_transform: Any = None
    eval_transform: Any = None
    download: bool = False
    target_type: str | None = None
    splitting: DatasetSplittingConfig | dict[str, Any] = field(
        default_factory=DatasetSplittingConfig
    )

    def __post_init__(self) -> None:
        if isinstance(self.splitting, dict):
            ratio = self.splitting.get("ratio", (0.70, 0.15, 0.15))
            self.splitting = DatasetSplittingConfig(
                strategy=self.splitting.get("strategy", "random"),
                ratio=tuple(ratio),
                random_seed=self.splitting.get("random_seed"),
            )
        else:
            self.splitting.ratio = tuple(self.splitting.ratio)
