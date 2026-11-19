import unittest
from dataclasses import dataclass

import torch
from torch.nn import Linear
from torch.optim import SGD
from torch.optim.lr_scheduler import OneCycleLR, StepLR

from core.callback import CallbackRegistry
from core.configs.model import ModelConfig
from core.data.datamodule import DataModuleBuilder
from core.data.datamodule.vision.image_datamodule import ImageDataModule
from core.data.splitter import SplitterRegistry
from core.loss_registry import LossRegistry
from core.models import ModelRegistry
from core.optimizer import OptimizerRegistry
from core.scheduler import SchedulerRegistry
from core.tasks import TaskRegistry


@dataclass
class ProbeModelConfig(ModelConfig):
    name: str = "probe"
    type: str = "probe"
    width: int = 3


class ComponentBuilderTest(unittest.TestCase):
    def test_optimizer_build_does_not_forward_name(self):
        original = {"name": "SGD", "lr": 0.02, "momentum": 0.5}
        snapshot = dict(original)
        parameter = torch.nn.Parameter(torch.zeros(2))

        optimizer = OptimizerRegistry.build(original, parameters=[parameter])

        self.assertIsInstance(optimizer, SGD)
        self.assertEqual(optimizer.defaults["lr"], 0.02)
        self.assertEqual(optimizer.defaults["momentum"], 0.5)
        self.assertNotIn("name", optimizer.defaults)
        self.assertEqual(original, snapshot)

    def test_optimizer_rejects_unknown_parameters(self):
        with self.assertRaisesRegex(ValueError, "Unknown parameters"):
            OptimizerRegistry.build(
                {"name": "adam", "lr": 0.01, "schedule": "cosine"},
                parameters=[torch.nn.Parameter(torch.zeros(1))],
            )

    def test_scheduler_names_match_configuration(self):
        parameter = torch.nn.Parameter(torch.zeros(2))
        optimizer = OptimizerRegistry.build(
            {"name": "sgd", "lr": 0.1},
            parameters=[parameter],
        )

        scheduler = SchedulerRegistry.build(
            {"name": "step", "step_size": 4},
            optimizer=optimizer,
        )
        one_cycle = SchedulerRegistry.build(
            {"name": "one_cycle", "max_lr": 0.1},
            optimizer=optimizer,
            loader=range(3),
            epochs=2,
        )

        self.assertIsInstance(scheduler, StepLR)
        self.assertIsInstance(one_cycle, OneCycleLR)
        self.assertIsNone(SchedulerRegistry.build(None, optimizer=optimizer))

    def test_splitter_is_registered_without_a_switch(self):
        splitter = SplitterRegistry.build("random", random_seed=1)
        self.assertEqual(splitter.random_seed, 1)
        self.assertTrue(SplitterRegistry.contains("KFold"))
        with self.assertRaises(NotImplementedError):
            SplitterRegistry.build("group")
        with self.assertRaisesRegex(ValueError, "Unknown splitter"):
            SplitterRegistry.build("missing")

    def test_callbacks_are_built_from_a_mapping(self):
        callbacks = CallbackRegistry.build_all(
            {"early_stopping": {"patience": 3, "monitor": "val_loss"}},
            visualizers=[],
            save_path="outputs/visualizations",
        )

        names = [type(callback).__name__ for callback in callbacks]
        self.assertEqual(
            names,
            ["EarlyStopping", "MetricLogger", "VisualizationCallback"],
        )
        self.assertEqual(callbacks[0].patience, 3)

    def test_task_build_accepts_the_yaml_metrics_block(self):
        task = TaskRegistry.build(
            {
                "type": "classification",
                "loss_fn": "cross_entropy",
                "metrics": {
                    "train": ["accuracy"],
                    "test": ["accuracy"],
                },
            }
        )

        self.assertEqual(len(task.train_metrics), 1)
        self.assertEqual(len(task.test_metrics), 1)
        self.assertEqual(type(task.loss_fn).__name__, "CrossEntropyLoss")

    def test_model_registry_uses_the_registered_factory(self):
        if not ModelRegistry.contains("probe"):
            ModelRegistry.register(
                "probe",
                ProbeModelConfig,
                lambda config: Linear(config.width, config.num_classes),
            )

        model = ModelRegistry.build(
            {
                "type": "Probe",
                "name": "probe",
                "width": 4,
                "num_classes": 2,
                "weights": {"name": "", "weight_path": None},
            }
        )

        self.assertIsInstance(model, Linear)
        self.assertEqual(model.in_features, 4)
        self.assertEqual(model.out_features, 2)
        with self.assertRaisesRegex(ValueError, "Unknown model type"):
            ModelRegistry.build({"type": "missing", "name": "x"})

    def test_datamodule_builder_returns_an_image_module(self):
        module = DataModuleBuilder.build(
            {
                "type": "image",
                "name": "toy",
                "data_path": "data/toy",
                "splitting": {"strategy": "random", "ratio": [0.7, 0.15, 0.15]},
            }
        )

        self.assertIsInstance(module, ImageDataModule)
        self.assertEqual(module.splitter.random_seed, None)

    def test_loss_registry_builds_cross_entropy(self):
        loss = LossRegistry.build("cross_entropy")
        self.assertEqual(type(loss).__name__, "CrossEntropyLoss")


if __name__ == "__main__":
    unittest.main()
