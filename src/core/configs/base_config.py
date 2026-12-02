from dataclasses import field
from typing import Any
from pydantic import BaseModel

class BaseConfig(BaseModel):
    """Common configuration shared by all experiments."""
    
    batch_size: int = 16 
    epochs: int = 10
    device: str = "cuda"  # or "cpu"
    use_grad_clip: bool = False
    num_workers: int = 4
    output_dir: str = "../outputs"
    dataset: str = "../data"
    model: str = "unet"
    data_augmentation: dict[str, Any]
    task : dict[str, Any]
    optimizer: dict[str, Any]
    scheduler: dict[str, Any] | None = None
    callbacks: dict[str, Any] = field(default_factory=dict)
    visualizers: dict[str, Any] = field(default_factory=dict) 
    
    