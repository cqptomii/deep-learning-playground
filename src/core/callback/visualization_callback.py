import os
import warnings
from typing import List

from ..visualization import BaseVisualizer
from .base_callback import BaseCallback

class VisualizationCallback(BaseCallback):

    def __init__(self, visualizers : List[BaseVisualizer], frequency : int = 1, save_path : str = "visualizations"):
        self.visualizers : List[BaseVisualizer] = visualizers
        self.frequency : int = frequency
        self.save_path : str = save_path or "visualizations"

    def on_epoch_end(self, trainer, epoch, metrics):
        """Method to add the training metrics computed into the different visualizers

        Args:
            trainer (Trainer): The trainer instance.
            epoch (int): The current epoch.
            metrics (_type_): The training metrics.
        """
        if epoch % self.frequency != 0:
            return

        for visualizer in self.visualizers:
            ## Check if the visualizer is with this stage
            if visualizer.stage == "train":
                visualizer.update(trainer, metrics)        
    def on_validation_end(self, trainer, metrics):
        """Method to add the validation metrics computed into the different visualizers

        Args:
            trainer (Trainer): The trainer instance.
            metrics (_type_): The validation metrics.
        """
        if trainer.current_epoch % self.frequency != 0:
            return
        
        for visualizer in self.visualizers:
            ## Check if the visualizer is with this stage
            if visualizer.stage == "validation":
                visualizer.update(trainer, metrics)
    
    def on_train_end(self, trainer):
        """Method to render and save visualization related to stage "train" and "validation"

        Args:
            trainer (Trainer): The trainer instance.
        """
        ## Render and save the visualizations at the end of training for stage "train" and "validation"
        for visualizer in self.visualizers:
            if visualizer.stage in ["train", "validation"]:
                self._render_and_save(visualizer)
    def on_test_end(self, trainer, metrics):
        """Method to render and save visualization related to stage "test"

        Args:
            trainer (Trainer): The trainer instance.
            metrics (_type_): The test metrics.
        """
        ## Render and save the visualizations at the end of testing for stage "test"
        for visualizer in self.visualizers:
            if visualizer.stage == "test":
                visualizer.update(trainer, metrics)
                self._render_and_save(visualizer)

    def _render_and_save(self, visualizer) -> None:
        """Render one visualizer and write its figure. A failure does not stop the others."""
        try:
            visualizer.render()
            visualizer.save(self._output_path(visualizer))
        except Exception as error:
            warnings.warn(
                f"Could not save {visualizer.__class__.__name__}: {error}",
                RuntimeWarning,
                stacklevel=2,
            )
        finally:
            visualizer.clear()

    def _output_path(self, visualizer) -> str:
        os.makedirs(self.save_path, exist_ok=True)
        title = getattr(visualizer, "plot_title", visualizer.__class__.__name__)
        filename = "".join(character if character.isalnum() else "_" for character in title).strip("_")
        return os.path.join(self.save_path, f"{filename}.png")