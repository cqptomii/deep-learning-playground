from pathlib import Path

from ..core.configs import EnvironmentConfig
from .learning_experiment import LearningExperiment

class DiffusionExperiment(LearningExperiment):
    
    def __init__(self):
        """Method to initialize the 
        """
        super().__init__("diffusion")

    def _build_environment(self) -> EnvironmentConfig:
        environment = super()._build_environment()
        
        ## Add the diffusion_examples callback to the environment if it is not already present
        if "diffusion_examples" in environment.callbacks:
            examples = environment.callbacks["diffusion_examples"] or {}
            examples.setdefault("save_dir", str(Path(environment.output_dir) / "examples"))
            environment.callbacks["diffusion_examples"] = examples
        
        return environment
