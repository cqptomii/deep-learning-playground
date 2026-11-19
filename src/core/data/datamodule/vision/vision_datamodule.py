
from ..datamodule import DataModule
from ...splitter import BaseSplitter, SplitterRegistry
from ...vision import ApplyTransform


class VisionDataModule(DataModule):

    def __init__(
        self,
        batch_size=32,
        num_workers=4,
        train_transform=None,
        eval_transform=None,
        split_strategy="random",
        split_ratio=(0.7, 0.15, 0.15),
        random_seed=None,
        target_type="label"
    ):
        super().__init__(batch_size, num_workers)

        self.train_transform = train_transform
        self.eval_transform = eval_transform
        self.split_ratio = split_ratio
        self.splitter: BaseSplitter = SplitterRegistry.build(
            split_strategy,
            random_seed=random_seed,
        )
        self.target_type = target_type

    def create_dataset(self):
        """Implemented by specialized vision DataModules."""
        raise NotImplementedError

    def setup(self):

        dataset = self.create_dataset()

        self.folds = self.splitter.split(
            dataset,
            self.split_ratio
        )

        self.folds = [
            (
                ApplyTransform(
                    train_ds,
                    self.train_transform,
                    self.target_type
                ),
                ApplyTransform(
                    val_ds,
                    self.eval_transform,
                    self.target_type
                ),
                ApplyTransform(
                    test_ds,
                    self.eval_transform,
                    self.target_type
                )
            )
            for train_ds, val_ds, test_ds in self.folds
        ]
