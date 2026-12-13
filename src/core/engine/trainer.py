from ..callback import BaseCallback
from ..tasks import BaseTask
from .evaluator import Evaluator
from .history import History

import os
import torch
from typing import List
from torch.nn.utils import clip_grad_norm_
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

class Trainer:
    def __init__(
        self,
        train_loader,
        val_loader,
        test_loader,
        models : List[torch.nn.Module],
        task : BaseTask,
        optimizers : List[torch.optim.Optimizer],
        schedulers : List[torch.optim.lr_scheduler.LRScheduler] = None,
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
        self.models = [model.to(device) for model in models]
        self.task = task
       
        ## Initialize the Exponential Moving Average (EMA) model if the task has an ema_decay attribute
        self._ema = None
        decay = getattr(task, "ema_decay", None)
        if decay is not None:
            self._ema = AveragedModel(self.models[0], multi_avg_fn=get_ema_multi_avg_fn(decay))
            self._ema.update_parameters(self.models[0])
            
        self.optimizers = [optimizer for optimizer in optimizers]
        self.schedulers = [scheduler for scheduler in schedulers] if schedulers is not None else None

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
        return [self._ema.module] if self._ema is not None else self.models
    
    def _train_epoch(self, epoch : int):
        """Method to train the model for one epoch.

        Args:
            epoch (int): Current epoch number

        Raises:
            ValueError: If no samples were processed during the training epoch.
        """
        
        ## Set the models to training mode
        for model in self.models:
            model.train()

        for metric in self.task.train_metrics:
            metric.reset()
        
        ## Init the loss for each model
        total_loss = { model_name: 0.0 for model_name in [type(model).__name__ for model in self.models] }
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

            for index, model in enumerate(self.models):
                
                ## Require grad for the model
                model.requires_grad_(True)
                ## Disable grad for the other models
                for j, other_model in enumerate(self.models):
                    if j != index:
                        other_model.requires_grad_(False)

                ## Reset the gradients of the optimizer to zero before the backward pass
                self.optimizers[index].zero_grad(set_to_none=True)
                ## Forward pass
                outputs = self.task.forward(model, batch)
        
                ## Compute the loss
                loss = self.task.compute_loss(outputs, batch)
                        
                ## Backward pass
                loss.backward()
                
                if self.grad_clip not in [None, False]:
                    clip_grad_norm_(
                        model.parameters(),
                        self.grad_clip,
                    )
                
                ## Update the model parameters
                self.optimizers[index].step()
                if self._ema is not None:
                    self._ema.update_parameters(self.models[index])
                
                ## Update the total loss and total samples for the epoch
                batch_size = self.task.get_batch_size(batch)
                total_loss[type(model).__name__] += loss.item() * batch_size
            
            ## Update the total number of samples processed during the epoch    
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
        
        ## Divide the loss by the total number of samples to get the average loss for the epoch
        results =  { 
                model_name: loss / total_samples for model_name, loss in total_loss.items() 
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

        ## Process Callbacks at the beginning of training
        for callback in self.callbacks:
            callback.on_train_begin(self)

        for epoch in range(self.epochs):

            self.current_epoch = epoch + 1

            ## Process Callbacks at the beginning of each epoch
            for callback in self.callbacks:
                callback.on_epoch_begin(
                    trainer=self,
                    epoch=self.current_epoch
                )

            ## Training
            train_metrics = self._train_epoch(epoch=self.current_epoch)

            ## Validation
            val_metrics = self._validate(epoch=self.current_epoch)
            epoch_metrics = {**train_metrics, **val_metrics}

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
                if scheduler is not None:
                    if isinstance(scheduler, ReduceLROnPlateau):
                        scheduler.step(val_metrics["val_loss"])
                    else:
                        scheduler.step()

        for callback in self.callbacks:
            callback.on_train_end(self)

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
                    if key == "loss":
                        continue
                    results[f"{prefix}_post_{name}_{key}"] = _stored_metric(value)

            for callback in self.callbacks:
                callback.on_test_end(self, results)
            return results
        finally:
            self.test_loader = previous_loader
            self.test_example_folder = previous_folder

    def save_model(self, path : str, model_index : int = 0):
        """Method to save the model

        Args:
            model_index (int): Index of the model to save. Defaults to 0.
            path (str): Path to save the model
        """
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save(self.evaluation_model(model_index).state_dict(), path)
        
    def get_history(self):
        """Method to get the training history

        Returns:
            History: The training history object.
        """
        return self.history


def _stored_metric(value):
    """Copy a metric so a later evaluation pass cannot overwrite it."""
    if torch.is_tensor(value):
        return value.detach().clone()
    return value
