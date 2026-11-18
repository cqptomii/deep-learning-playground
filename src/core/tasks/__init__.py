from .task_registry import TaskRegistry
from .base_task import BaseTask
from .classification_task import ClassificationTask
from ..configs import ClassificationTaskConfig

__version__ = "1.0.0"


def __init_tasks():
    """Initialize the task registry with the available tasks."""
    TaskRegistry.register(
        "classification",
        ClassificationTask,
        ClassificationTaskConfig,
    )
    
__init_tasks()

def get_task(task_type: str, train_metrics=None, test_metrics=None, loss_fn=None):
    """
    Factory function to get the appropriate task class based on the task type.

    Args:
        task_type (str): The type of task (e.g., "classification").
        train_metrics (List[BaseMetric]): List of metrics for training.
        test_metrics (List[BaseMetric]): List of metrics for testing.
        loss_fn: Loss function to be used for the task.
    Returns:
        BaseTask: An instance of the appropriate task class.
    """
    return TaskRegistry.get(
        {
            "type": task_type,
            "train_metrics": train_metrics or [],
            "test_metrics": test_metrics or [],
            "loss_fn": loss_fn or "cross_entropy",
        }
    )


__all__ = [
    "BaseTask",
    "ClassificationTask",
    "TaskRegistry",
]