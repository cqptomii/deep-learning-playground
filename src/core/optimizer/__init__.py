from torch.optim import (
    SGD, Adam, AdamW, RMSprop, Adagrad, LBFGS
)
from core.configs.optimizer import SGDConfig, AdamConfig, AdamWConfig, RMSpropConfig, AdagradConfig, LBFGSConfig
from .optimizer_registry import OptimizerRegistry

_REGISTERED = False


def register_optimizers():
    """Register SGD, Adam, AdamW, RMSprop, Adagrad and LBFGS.

    A second call does nothing.
    """
    global _REGISTERED
    if _REGISTERED:
        return

    OptimizerRegistry.register("sgd", SGD, SGDConfig)
    OptimizerRegistry.register("adam", Adam, AdamConfig)
    OptimizerRegistry.register("adamw", AdamW, AdamWConfig)
    OptimizerRegistry.register("rmsprop", RMSprop, RMSpropConfig)
    OptimizerRegistry.register("adagrad", Adagrad, AdagradConfig)
    OptimizerRegistry.register("lbfgs", LBFGS, LBFGSConfig)
    _REGISTERED = True


register_optimizers()

__version__ = "0.1.0"

__all__ = [
    "OptimizerRegistry",
]