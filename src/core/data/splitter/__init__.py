from .base_splitter import BaseSplitter
from .stratified_splitter import StratifiedSplitter
from .splitter_registry import SplitterRegistry
from .random_splitter import RandomSplitter
from .stratified_kfold_splitter import StratifiedKFoldSplitter

_REGISTERED = False


def _build_group(random_seed=None, **kwargs):
    """Raise because the group splitter is not implemented yet.

    Args:
        random_seed (int | None): Unused seed reserved for the future splitter.
        **kwargs: Unused splitter parameters.

    Raises:
        NotImplementedError: Always.
    """
    raise NotImplementedError("Group splitter is not implemented yet.")


def register_splitters() -> None:
    """Register the random, stratified, k-fold and group splitting strategies.

    A second call does nothing. The group strategy raises when it is built.
    """
    global _REGISTERED
    if _REGISTERED:
        return

    SplitterRegistry.register(
        "random",
        lambda random_seed=None, **kwargs: RandomSplitter(random_seed=random_seed),
    )
    SplitterRegistry.register(
        "stratified",
        lambda random_seed=None, **kwargs: StratifiedSplitter(random_seed=random_seed),
    )
    SplitterRegistry.register(
        "kfold",
        lambda random_seed=None, **kwargs: StratifiedKFoldSplitter(
            random_seed=random_seed,
            **kwargs,
        ),
    )
    SplitterRegistry.register("group", _build_group)
    _REGISTERED = True


register_splitters()

__version__ = "1.0.0"

__all__ = [
    "BaseSplitter",
    "StratifiedSplitter",
    "SplitterRegistry",
    "RandomSplitter",
    "StratifiedKFoldSplitter",
]