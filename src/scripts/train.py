from core.callback import CallbackRegistry
from core.data.datamodule import DataModuleBuilder
from core.data.vision import build_split_transforms
from core.engine import Trainer
from core.models import ModelRegistry
from core.optimizer import OptimizerRegistry
from core.scheduler import SchedulerRegistry
from core.tasks import TaskRegistry
from core.visualization import process_visualizers
import os
import torch

def train(environment : dict):
    """
    Train the model based on the provided environment.

    Args:
        environment (dict): The environment containing configurations and settings for training.

    Returns:
        tuple: The training history and the test results.
    """
    
    ### Extract Hyperparameters and configurations from the environment
    
    BATCH_SIZE = environment.get("batch_size")
    EPOCHS = environment.get("epochs")
    DEVICE = environment.get("device")

    ## Check if the device is available
    if DEVICE == "cuda" and not torch.cuda.is_available():
        print("CUDA is not available. Training on CPU.")
        DEVICE = "cpu"
    
    USE_GRAD_CLIP = environment.get("use_grad_clip", False)
    
    ## Setup the output_dir
    OUTPUT_DIR = environment.get("output_dir")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    LOG_DIR = os.path.join(OUTPUT_DIR, "logs")
    os.makedirs(LOG_DIR, exist_ok=True)
    VISU_DIR = os.path.join(OUTPUT_DIR, "visualizations")
    os.makedirs(VISU_DIR, exist_ok=True)
    
    
    ##
    ## Task Creation
    ##
    
    task_config = environment.get("task")
    
    ### Create the task based on the configuration
    task = TaskRegistry.build(task_config)
    
    ##
    ## Dataset Creation
    ##
    
    ## Create the dataset based on the configuration
    augmentation = environment.get("data_augmentation", {})
    train_transform, eval_transform = build_split_transforms(
        augmentation.get("train"),
        augmentation.get("validation"),
    )
    dataset_config = {
        **environment["dataset"],
        "batch_size": BATCH_SIZE,
        "num_workers": environment.get("num_workers", 0),
        "train_transform": train_transform,
        "eval_transform": eval_transform,
    }
    
    ## Get the train, validation, and test dataloaders
    train_dataloader, validation_dataloader, test_dataloader = (
        DataModuleBuilder.build(dataset_config).dataloaders()
    )
    
    
    ##
    ## Model Creation
    ##
    
    ## Create the model based on the configuration
    model_config : dict = environment.get("model", {})
    model = ModelRegistry.build(model_config)
    
    ##
    ## Optimizer, Scheduler and Callbacks Creation
    ##
    
    ## Create the optimizer
    optimizer_config = environment.get("optimizer")
    
    optimizer = OptimizerRegistry.build(
        optimizer_config,
        parameters=model.parameters(),
    )
    
    ## Create the scheduler if it's provided
    scheduler_config = environment.get("scheduler", {})
    if scheduler_config:
        scheduler = SchedulerRegistry.build(
            scheduler_config,
            optimizer=optimizer,
            loader=train_dataloader,
            epochs=EPOCHS,
        )
    else:
        scheduler = None
        
    
    ## Create visualizers based on the configuration
    visualization = environment.get("visualizers")
    visualization = process_visualizers(visualization)
    
    ## Create callbacks 
    callbacks = environment.get("callbacks")
    callbacks = CallbackRegistry.build_all(
        callbacks,
        visualizers=visualization,
        save_path=VISU_DIR,
    )
    
    
    ## Create the trainer
    trainer = Trainer(
        model=model,
        task=task,
        optimizer=optimizer,
        scheduler=scheduler,
        train_loader=train_dataloader,
        val_loader=validation_dataloader,
        test_loader=test_dataloader,
        callbacks=callbacks,
        device=DEVICE,
        grad_clip=USE_GRAD_CLIP,
        epochs=EPOCHS
    )
    
    ## Train the model
    TRAINING_HISTORY = trainer.fit()
    
    ## Test the model on the test set
    TEST_RESULTS = trainer.test()

    ## Return the history and the test results
    return TRAINING_HISTORY, TEST_RESULTS