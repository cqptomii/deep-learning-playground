from abc import ABC, abstractmethod
from pathlib import Path
from ..core.parser import Parser
from ..scripts import train, evaluate
from ..core.configs import BaseConfig, EnvironmentConfig

class LearningExperiment(ABC):
    
    def __init__(self, experiment_type : str):
        src_dir = Path(__file__).resolve().parents[1]
        self.config_dir = src_dir / "configs" / experiment_type
        self.environment = None
            
    def _build_environment(self) -> EnvironmentConfig:
        """
        Base method which load and build the experiment environment from different json files
        """
        
        base_config_file = self.config_dir / "base_config.json"
        ## Load main config file
        base_config = Parser.parse(base_config_file, "json")
        
        ## Convert base_config to BaseConfig object
        base_config_obj = BaseConfig(**base_config)
        
        ## Extract the dataset and model config files
        dataset_config_file =  self.config_dir / base_config_obj.dataset
        model_config_file = self.config_dir / base_config_obj.model
        
        ## Load the dataset and model config files
        dataset_config = Parser.parse(dataset_config_file, "json")
        model_config = Parser.parse(model_config_file, "json")
        
        ## Update the save_dir and model_name into model_checkpoint callback
        if "model_checkpoint" in base_config_obj.callbacks:
            model_checkpoint_callback = base_config_obj.callbacks["model_checkpoint"]
            save_dir = Path(base_config_obj.output_dir) / "checkpoints"
            model_name = model_config.get("name", "model")
            model_checkpoint_callback["save_dir"] = str(save_dir)
            model_checkpoint_callback["model_name"] = model_name

        ## Build the environment dictionary
        environment : EnvironmentConfig = EnvironmentConfig(
            batch_size=base_config_obj.batch_size,
            epochs=base_config_obj.epochs,
            num_workers=base_config_obj.num_workers,
            use_grad_clip=base_config_obj.use_grad_clip,
            device=base_config_obj.device,
            output_dir=base_config_obj.output_dir,
            data_augmentation=base_config_obj.data_augmentation,
            task=base_config_obj.task,
            dataset=dataset_config,
            model=model_config,
            optimizer=base_config_obj.optimizer,
            scheduler=base_config_obj.scheduler,
            callbacks=base_config_obj.callbacks,
            visualizers=base_config_obj.visualizers
        )
        
        return environment
    def launch_expirement(self):
        """
        Launch the experiment by building the environment and then launching the training
        """

        ## Build the environment
        self.environment = self._build_environment()
            
        ## launch the training
        history, test_results = train(self.environment)
        print("Training completed successfully.")
        print(test_results)
        
        