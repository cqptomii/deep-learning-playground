from abc import ABC, abstractmethod
from pathlib import Path
from core.parser import Parser
from scripts import train, evaluate
from core.configs import BaseConfig, DatasetConfig, ModelConfig, EnvironmentConfig
from typing import Dict, Any

class LearningExperiment(ABC):
    
    def __init__(self, experiment_type : str):
        self.main_config_dir = f"../configs/{experiment_type}/"
        self.environment = None
            
    def _build_environment(self) -> EnvironmentConfig:
        """
        Base method which load and build the experiment environment from different json files
        """
        
        base_config_file = self.main_config_dir + "/base_config.json"
        ## Load main config file
        base_config = Parser.parse(base_config_file, "json")
        
        ## Convert base_config to BaseConfig object
        base_config_obj = BaseConfig(**base_config)
        
        ## Extract the dataset and model config files
        dataset_config_file =  self.main_config_dir + "/" + base_config_obj.dataset
        model_config_file = self.main_config_dir + "/" + base_config_obj.model
        
        ## Load the dataset and model config files
        dataset_config = Parser.parse(dataset_config_file, "json")
        model_config = Parser.parse(model_config_file, "json")
        
        ## Update the save_dir into model_checkpoint callback
        if "model_checkpoint" in base_config_obj.callbacks:
            model_checkpoint_callback = base_config_obj.callbacks["model_checkpoint"]
            save_dir = Path(base_config_obj.output_dir) / "checkpoints"
            model_checkpoint_callback["save_dir"] = str(save_dir)
        
        ## Convert the dataset and model config to their respective objects
        dataset_config_obj = DatasetConfig(**dataset_config)
        model_config_obj = ModelConfig(**model_config)
        
        
        ## Build the environment dictionary
        environment : EnvironmentConfig = EnvironmentConfig(
            batch_size=base_config_obj.batch_size,
            epochs=base_config_obj.epochs,
            device=base_config_obj.device,
            output_dir=base_config_obj.output_dir,
            task=base_config_obj.task,
            dataset=dataset_config_obj,
            model=model_config_obj,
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
            
        ## launch the training
        history, test_results = train(self.environment)
        print("Training completed successfully.")
        print(test_results)
        
        