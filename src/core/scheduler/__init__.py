from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    ExponentialLR,
    MultiStepLR,
    OneCycleLR,
    ReduceLROnPlateau,
    StepLR,
)

from ..config_loading import parameters_from_config
from ..configs.scheduler import (
    CosineAnnealingLRConfig,
    ExponentialLRConfig,
    MultiStepLRConfig,
    OneCycleLRConfig,
    ReduceLROnPlateauConfig,
    StepLRConfig,
)
from .scheduler_registry import SchedulerRegistry

_OPTIONAL_ONE_CYCLE = {"total_steps", "epochs", "steps_per_epoch"}
_REGISTERED = False


def _scheduler_factory(scheduler_class):
    """Adapt a PyTorch scheduler class to the registry factory signature.

    Args:
        scheduler_class: PyTorch scheduler constructor.

    Returns:
        Callable: Factory that receives a validated configuration and an optimizer.
    """

    def factory(config, optimizer, loader=None, epochs=None):
        """Instantiate the scheduler from the validated configuration.

        Args:
            config: Validated scheduler configuration.
            optimizer: Optimizer controlled by the scheduler.
            loader: Unused for schedulers that do not depend on the loader length.
            epochs (int | None): Unused for schedulers that do not depend on the epoch count.

        Returns:
            The PyTorch scheduler instance.
        """
        return scheduler_class(
            optimizer,
            **parameters_from_config(config, exclude={"name"}),
        )

    return factory


def _build_one_cycle(config, optimizer, loader=None, epochs=None):
    """Build ``OneCycleLR`` and complete the schedule length from the training run.

    Args:
        config: Validated ``OneCycleLR`` configuration.
        optimizer: Optimizer controlled by the schedule.
        loader: Training loader. Its length becomes ``steps_per_epoch`` when
            the configuration does not set that value.
        epochs (int | None): Epoch count used when the configuration leaves it empty.

    Returns:
        torch.optim.lr_scheduler.OneCycleLR: The constructed schedule.

    Raises:
        ValueError: If neither ``total_steps`` nor ``epochs`` with
            ``steps_per_epoch`` can be determined.
    """
    params = parameters_from_config(config, exclude={"name"})
    if params.get("epochs") is None and epochs is not None:
        params["epochs"] = epochs
    if params.get("steps_per_epoch") is None and loader is not None:
        params["steps_per_epoch"] = len(loader)

    for key in _OPTIONAL_ONE_CYCLE:
        if params.get(key) is None:
            params.pop(key, None)

    has_total_steps = "total_steps" in params
    has_epoch_schedule = "epochs" in params and "steps_per_epoch" in params
    if not has_total_steps and not has_epoch_schedule:
        raise ValueError(
            "OneCycleLR requires total_steps, or epochs together with "
            "steps_per_epoch. Set them in the configuration, or pass epochs "
            "and the training loader to SchedulerRegistry.build."
        )
    return OneCycleLR(optimizer, **params)


def register_schedulers() -> None:
    """Register the built-in schedulers under the names used in configuration files.

    The names are ``step``, ``multistep``, ``exponential``, ``cosine``,
    ``reduce_on_plateau`` and ``one_cycle``. A second call does nothing.
    """
    global _REGISTERED
    if _REGISTERED:
        return

    SchedulerRegistry.register("step", StepLRConfig, _scheduler_factory(StepLR))
    SchedulerRegistry.register(
        "multistep",
        MultiStepLRConfig,
        _scheduler_factory(MultiStepLR),
    )
    SchedulerRegistry.register(
        "exponential",
        ExponentialLRConfig,
        _scheduler_factory(ExponentialLR),
    )
    SchedulerRegistry.register(
        "cosine",
        CosineAnnealingLRConfig,
        _scheduler_factory(CosineAnnealingLR),
    )
    SchedulerRegistry.register(
        "reduce_on_plateau",
        ReduceLROnPlateauConfig,
        _scheduler_factory(ReduceLROnPlateau),
    )
    SchedulerRegistry.register("one_cycle", OneCycleLRConfig, _build_one_cycle)
    _REGISTERED = True


register_schedulers()

__version__ = "0.1.0"

__all__ = [
    "SchedulerRegistry",
]
