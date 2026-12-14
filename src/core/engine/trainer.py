from ..callback import BaseCallback
from ..tasks import BaseTask
from .evaluator import Evaluator
from .history import History

import os
from time import perf_counter
import torch
from typing import List
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

class Trainer:
    def __init__(
        self,
        train_loader,
        val_loader,
        test_loader,
        model,
        task : BaseTask,
        optimizer : torch.optim.Optimizer,
        scheduler = None,
        callbacks : List[BaseCallback] = None,
        device : str ="cpu",
        grad_clip=None,
        epochs : int = 10
    ):
        ## DataLoaders
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        
        ## Create the Evaluator object
        self.evaluator = Evaluator(task=task, device=device)
        
        ## Model
        self.model = model.to(device)
        self.task = task
       
        ## Initialize the Exponential Moving Average (EMA) model if the task has an ema_decay attribute
        self._ema = None
        decay = getattr(task, "ema_decay", None)
        if decay is not None:
            self._ema = AveragedModel(self.model, multi_avg_fn=get_ema_multi_avg_fn(decay))
            self._ema.update_parameters(self.model)
            
        self.optimizers = _as_list(optimizer)
        self.schedulers = [s for s in _as_list(scheduler) if s is not None]

        self.callbacks = callbacks or []
        self.stop_training = False    
    
        self.device = device
        self.grad_clip = grad_clip

        self.epochs = epochs
        self.current_epoch = 0
        self.postprocessors = []
        
        ## Initialize the history where we will store the metrics for each epoch
        self.history = History()

    @property
    def evaluation_model(self):
        """Use the same weights for scoring, generated examples and checkpoints."""
        return self._ema.module if self._ema is not None else self.model
      
    def _train_epoch(self, epoch : int):
        """Method to train the model for one epoch.

        Args:
            epoch (int): Current epoch number

        Raises:
            ValueError: If no samples were processed during the training epoch.
        """
        
        ## Set the model to training mode
        self.model.train()

        for metric in self.task.train_metrics:
            metric.reset()
        
        total_loss = 0.0
        total_samples = 0
        
        ## Call the callbacks at the beginning of the training epoch
        for batch_idx, batch in enumerate(self.train_loader):
            for callback in self.callbacks:
                callback.on_train_batch_begin(
                    trainer=self,
                    batch_idx=batch_idx
                )

            ## Move the batch data to the specified device
            batch = self.task.to_device(batch, self.device)
            
            ## Optimization step (the task decides how many forward/backward passes it needs)
            outputs, loss = self.task.train_step(
                self.model,
                batch,
                self.optimizers,
                self.grad_clip,
            )

            if self._ema is not None:
                self._ema.update_parameters(self.model)
            
            ## Update the total loss and total samples for the epoch
            batch_size = self.task.get_batch_size(batch)
            total_loss += loss.item() * batch_size
            total_samples += batch_size
            
            ## Update the metrics for the current batch
            for metric in self.task.train_metrics:
                metric.update(outputs, batch)
                
            ## Call the callbacks at the end of each training batch
            for callback in self.callbacks:
                callback.on_train_batch_end(
                    trainer=self,
                    batch_idx=batch_idx
                )
            
        if total_samples == 0:
            raise ValueError("No samples were processed during the training epoch.")
        
        results = {
            "train_loss": total_loss / total_samples,
        }
        
        # Compute epoch metrics
        for metric in self.task.train_metrics:
            results[f"train_{metric.metric_name}"] = metric.compute()

        return results
        
    def _validate(self, epoch : int):
        """Method to validate the model

        Args:
            epoch (int): Current epoch number

        Returns:
            dict: Results of the evaluation on the validation set
        """
        ## Call the callbacks at the beginning of the validation phase
        for callback in self.callbacks:
            callback.on_validation_begin(self)

        
        results = self.evaluator.evaluate(
            self.evaluation_model,
            self.val_loader,
            phase="validation",
        )

        results = {
            f"val_{key}": value
            for key, value in results.items()
        }

        for callback in self.callbacks:
            callback.on_validation_end(self, results)

        return results
    
    def fit(self):
        """ Method to train the mode

        Returns:
            History: The training history object.
        """

        fit_start = perf_counter()
        ## Process Callbacks at the beginning of training
        for callback in self.callbacks:
            callback.on_train_begin(self)

        for epoch in range(self.epochs):

            epoch_start = perf_counter()
            self.current_epoch = epoch + 1

            ## Process Callbacks at the beginning of each epoch
            for callback in self.callbacks:
                callback.on_epoch_begin(
                    trainer=self,
                    epoch=self.current_epoch
                )

            ## Training
            train_start = perf_counter()
            train_metrics = self._train_epoch(epoch=self.current_epoch)
            train_seconds = perf_counter() - train_start

            ## Validation
            val_metrics = self._validate(epoch=self.current_epoch)
            durations = {
                "epoch_train_seconds": train_seconds,
                "epoch_seconds": perf_counter() - epoch_start,
            }
            self.history.epoch_durations[self.current_epoch] = durations
            epoch_metrics = {**train_metrics, **val_metrics, **durations}

            for callback in self.callbacks:
                callback.on_epoch_end(
                    trainer=self,
                    epoch=self.current_epoch,
                    metrics=epoch_metrics
                )

            if self.stop_training:
                break

            ## Update the learning rate scheduler if it is provided
            for scheduler in self.schedulers:
                if isinstance(scheduler, ReduceLROnPlateau):
                    optimizer_index = next(
                        (index for index, optimizer in enumerate(self.optimizers)
                         if optimizer is scheduler.optimizer),
                        None,
                    )
                    if optimizer_index is None:
                        raise ValueError("A plateau scheduler must use a trainer optimizer.")
                    monitor = self.task.scheduler_monitor(optimizer_index)
                    if monitor not in val_metrics:
                        raise ValueError(f"Plateau scheduler requires validation metric {monitor!r}.")
                    scheduler.step(val_metrics[monitor])
                else:
                    scheduler.step()

        for callback in self.callbacks:
            callback.on_train_end(self)

        self.history.training_duration_seconds = perf_counter() - fit_start
        return self.history
    
    def test(self, loader=None, prefix: str = "test", example_folder: str | None = None):
        """Evaluate one loader and prefix every metric name.

        The default loader is the split used during training. A custom folder
        passes its own loader and a distinct prefix, so its scores stay beside
        the original test scores. Mask examples are written under
        ``example_folder``.

        Args:
            loader: Batches to score. Defaults to the training test loader.
            prefix: Text placed before each metric name.
            example_folder: Folder name used by the mask-example callback.
                Defaults to ``prefix``.

        Returns:
            dict: Loss, metrics, and one entry per post-processing.

        Raises:
            ValueError: If no loader is available.
        """
        if loader is None:
            loader = self.test_loader
        if loader is None:
            raise ValueError("No test loader is available.")

        previous_loader = self.test_loader
        previous_folder = getattr(self, "test_example_folder", None)
        self.test_loader = loader
        self.test_example_folder = example_folder or prefix
        try:
            for callback in self.callbacks:
                callback.on_test_begin(self)

            results = {
                f"{prefix}_{key}": _stored_metric(value)
                for key, value in self.evaluator.evaluate(
                    self.evaluation_model,
                    loader,
                    phase="test",
                ).items()
            }
            for name, processor in self.postprocessors:
                processed = self.evaluator.evaluate(
                    self.evaluation_model,
                    loader,
                    postprocessor=processor,
                )
                for key, value in processed.items():
                    if key == "loss" or key.endswith("_loss"):
                        continue
                    results[f"{prefix}_post_{name}_{key}"] = _stored_metric(value)

            for callback in self.callbacks:
                callback.on_test_end(self, results)
            return results
        finally:
            self.test_loader = previous_loader
            self.test_example_folder = previous_folder

    def save_model(self, path : str):
        """Method to save the model

        Args:
            path (str): Path to save the model
        """
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save(self.evaluation_model.state_dict(), path)
        
    def get_history(self):
        """Method to get the training history

        Returns:
            History: The training history object.
        """
        return self.history


def _as_list(value) -> list:
    """Wrap a single optimizer/scheduler into a list; keep sequences as lists."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _stored_metric(value):
    """Copy a metric so a later evaluation pass cannot overwrite it."""
    if torch.is_tensor(value):
        return value.detach().clone()
    return value
