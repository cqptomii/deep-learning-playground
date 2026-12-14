from ..loss_registry import get_loss_fn
from ..metrics import get_metrics
from ..configs import (
    ClassificationTaskConfig,
    DiffusionTaskConfig,
    GANTaskConfig,
    SegmentationTaskConfig,
    VAETaskConfig,
)
from .base_task import BaseTask
from .classification_task import ClassificationTask
from .segmentation_task import SegmentationTask
from .diffusion_task import DiffusionTask
from .gan_task import GANTask
from .vae_task import VAETask
from .task_registry import TaskRegistry

from ..models.diffusion import LinearSchedule, CosineSchedule, DDPM, DDIM

__version__ = "1.0.0"

_REGISTERED = False


def _build_diffusion_process(process_config: dict):
    """Build the DDPM/DDIM process from its schedule and architecture config.

    Args:
        process_config: Mapping with ``architecture`` and ``schedule`` entries.
            ``clip_x0`` supplies the training normalization for either sampler.
    """

    schedule_config = process_config.get("schedule")
    if not isinstance(schedule_config, dict):
        raise ValueError("Diffusion process requires a schedule configuration.")
    schedule_config = dict(schedule_config)
    schedule_name = schedule_config.pop("name", "").lower()
    if schedule_name == "linear":
        schedule = LinearSchedule(**schedule_config)
    elif schedule_name == "cosine":
        schedule = CosineSchedule(**schedule_config)
    else:
        raise ValueError(f"Unknown schedule type: {schedule_name!r}.")

    architecture_name = process_config.get("architecture")
    architecture = {"ddpm": DDPM, "ddim": DDIM}.get(architecture_name)
    if architecture is None:
        raise ValueError(f"Unknown architecture type: {architecture_name!r}.")

    return architecture(
        schedule=schedule,
        clip_x0=process_config.get("clip_x0"),
        guidance_scale=process_config.get("guidance_scale", 1.0),
    )

def _task_factory(task_class):
    """Return a factory that resolves metrics and the loss before creating the task.

    Args:
        task_class: Task class to instantiate.

    Returns:
        Callable: Factory that receives a validated task configuration.
    """

    def factory(config):
        """Instantiate the task from a validated configuration.

        Args:
            config: Task configuration whose metrics and loss name are resolved here.

        Returns:
            The task instance.
        """
        
        settings = {
            "train_metrics": get_metrics(config.train_metrics),
            "test_metrics": get_metrics(config.test_metrics),
            "loss_fn": get_loss_fn(config.loss_fn),
        }
        if config.type == "diffusion":
            return task_class(
                **settings,
                process=_build_diffusion_process(config.process),
                class_conditioned=config.class_conditioned,
                class_dropout_prob=config.class_dropout_prob,
                ema_decay=config.ema_decay,
                lambda_vlb=config.lambda_vlb,
            )
        if config.type == "vae":
            return task_class(
                **settings,
                class_conditioned=config.class_conditioned,
                beta_kl=config.beta_kl,
            )
        if config.type == "gan":
            return task_class(
                **settings, 
                class_conditioned=config.class_conditioned,
                mean=config.mean, 
                std=config.std,
            )
        return task_class(**settings)

    return factory


def register_tasks() -> None:
    """Register the classification and segmentation tasks.

    A second call does nothing.
    """
    global _REGISTERED
    if _REGISTERED:
        return

    TaskRegistry.register(
        "classification",
        ClassificationTaskConfig,
        _task_factory(ClassificationTask),
    )
    TaskRegistry.register(
        "segmentation",
        SegmentationTaskConfig,
        _task_factory(SegmentationTask),
    )
    TaskRegistry.register(
        "diffusion",
        DiffusionTaskConfig,
        _task_factory(DiffusionTask),
    )
    TaskRegistry.register("vae", VAETaskConfig, _task_factory(VAETask))
    TaskRegistry.register("gan", GANTaskConfig, _task_factory(GANTask))
    _REGISTERED = True


register_tasks()


def get_task(task_type: str, train_metrics=None, test_metrics=None, loss_fn=None):
    """Build a task from separate arguments.

    Args:
        task_type (str): Registered task type.
        train_metrics (list | None): Metric names or configurations used during training.
        test_metrics (list | None): Metric names or configurations used during evaluation.
        loss_fn (str | None): Registered loss name. Defaults to ``cross_entropy``.

    Returns:
        The task produced by ``TaskRegistry.build``.
    """
    config = {
        "type": task_type,
        "train_metrics": train_metrics or [],
        "test_metrics": test_metrics or [],
    }
    if loss_fn:
        config["loss_fn"] = loss_fn
    return TaskRegistry.build(config)


__all__ = [
    "BaseTask",
    "ClassificationTask",
    "SegmentationTask",
    "VAETask",
    "GANTask",
    "TaskRegistry",
    "get_task",
]
