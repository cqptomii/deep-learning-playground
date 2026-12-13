from ..tasks import BaseTask

from typing import List

import torch


class Evaluator:
    def __init__(self, task : BaseTask, device : str):
        self.task = task
        self.device = device

    @torch.no_grad() ## Disable gradient computation for evaluation 
    def evaluate(
        self,
        models: List[torch.nn.Module],
        dataloader,
        postprocessor=None,
        phase: str = "test",
    ) -> dict:
        """Score one data split.

        The loss always uses the raw logits. When ``postprocessor`` is set,
        the metrics instead read the post-processed class map.

        Args:
            models: List of models to evaluate.
            dataloader: Batches of inputs and targets.
            postprocessor: Optional callable applied to the model output
                before the metrics. It returns a class map.

        Returns:
            dict: ``loss`` and one entry per test metric.
        """
        if phase not in {"validation", "test"}:
            raise ValueError(f"Unknown evaluation phase: {phase!r}.")

        metrics = self.task.test_metrics
        if phase == "validation":
            metrics = [
                metric
                for metric in metrics
                if getattr(metric, "compute_on_validation", True)
            ]

        ## Set the models to evaluation mode
        for model in models:
            model.eval()

        for metric in metrics:
            metric.reset()
        
        ## Initialize the total loss and total samples
        total_loss = { f"loss_{model_name}": 0.0 for model_name in [type(model).__name__ for model in models] }
        total_samples = 0
        
        for batch in dataloader:
            ## Move the inputs and targets to the device
            batch = self.task.to_device(batch, self.device)

            
            for index, model in enumerate(models):
                ## Forward pass
                outputs = self.task.forward(model, batch)
                
                ## Compute the loss
                loss = self.task.compute_loss(outputs, batch)
                batch_size = self.task.get_batch_size(batch)
                
                ## Update the total loss and total samples
                total_loss[type(model).__name__] += loss.item() * batch_size
                
                metric_outputs = outputs
                if postprocessor is not None:
                    metric_outputs = _scores_from_labels(
                        postprocessor.apply(outputs),
                        outputs.shape[1],
                    )
                
            total_samples += batch_size
            
            ## Update the metrics for the evaluation
            for metric in metrics:
                metric.update_for_evaluation(
                    model,
                    self.task,
                    metric_outputs,
                    batch,
                )

        if total_samples == 0:
            raise ValueError("No samples were processed.")

        results = { loss_key : total_loss[loss_key] / total_samples for loss_key in total_loss.keys() } 
        
        ## Compute the metrics for the evaluation
        for metric in metrics:
            results[metric.metric_name] = metric.compute()
        
        return results


def _scores_from_labels(labels: torch.Tensor, class_count: int) -> torch.Tensor:
    """Build class scores whose argmax is exactly ``labels``."""
    if labels.ndim != 3:
        raise ValueError(
            "A post-processed batch must have shape (N, H, W). "
            f"Got {tuple(labels.shape)}."
        )
    scores = torch.zeros(
        labels.shape[0],
        class_count,
        labels.shape[1],
        labels.shape[2],
        device=labels.device,
        dtype=torch.float32,
    )
    scores.scatter_(1, labels.long().unsqueeze(1), 1.0)
    return scores