from dataclasses import fields

from ..configs import TaskConfig
from ..loss_registry import get_loss_fn
from ..metrics import get_metrics


class TaskRegistry:

    _registry = {}

    @classmethod
    def register(cls, name: str, task_class, config_class: TaskConfig):
        """Register a task class with its corresponding config dataclass."""
        cls._registry[name.lower()] = {
            "task": task_class,
            "config": config_class,
        }

    @classmethod
    def get(cls, config: dict):
        """Build a task from a configuration dictionary."""
        config = config.copy()
        name = config.pop("type", None)

        if name is None:
            raise ValueError("Missing task type.")

        entry = cls._registry.get(name.lower())
        if entry is None:
            raise ValueError(f"Unknown task: {name}")

        task_config = entry["config"](**config)
        parameters = {
            field.name: getattr(task_config, field.name)
            for field in fields(task_config)
            if field.name != "type"
        }
        parameters["train_metrics"] = get_metrics(parameters["train_metrics"])
        parameters["test_metrics"] = get_metrics(parameters["test_metrics"])
        parameters["loss_fn"] = get_loss_fn(parameters["loss_fn"])

        return entry["task"](**parameters)
