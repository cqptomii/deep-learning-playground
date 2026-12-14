from ..core.callback import CallbackRegistry
from ..core.postprocessing import build_postprocessor
from ..core.data.datamodule import DataModuleBuilder
from ..core.data.datasets import DatasetBuilder
from ..core.data.vision import ApplyTransform, build_segmentation_transforms, build_split_transforms
from ..core.engine import Trainer
from ..core.models import ModelRegistry
from ..core.optimizer import OptimizerRegistry
from ..core.scheduler import SchedulerRegistry
from ..core.tasks import DiffusionTask, GANTask, TaskRegistry, VAETask
from ..core.visualization import process_visualizers
from ..core.configs import EnvironmentConfig
import torch, os
from torch.utils.data import DataLoader, Subset


def _dataset_class_names(dataset) -> tuple[str, ...]:
    """Read the training dataset's class names in label order."""
    while isinstance(dataset, (ApplyTransform, Subset)):
        dataset = dataset.dataset

    class_to_idx = getattr(dataset, "class_to_idx", None)
    if class_to_idx:
        classes = sorted(class_to_idx.items(), key=lambda item: item[1])
        if any(label != index for index, (_, label) in enumerate(classes)):
            raise ValueError("Class conditioning requires consecutive labels starting at 0.")
        return tuple(str(name) for name, _ in classes)

    class_names = getattr(dataset, "classes", None)
    if class_names is not None and len(class_names) > 0:
        return tuple(str(name) for name in class_names)

    for attribute in ("targets", "labels"):
        targets = getattr(dataset, attribute, None)
        if targets is not None:
            labels = torch.as_tensor(targets)
            if labels.ndim == 1 and not labels.is_floating_point() and not labels.is_complex():
                class_ids = labels.unique().tolist()
                if class_ids and class_ids == list(range(len(class_ids))):
                    return tuple(str(label) for label in class_ids)

    raise ValueError("Class conditioning needs dataset classes or consecutive integer labels starting at 0.")

def _build_custom_test_loader(environment: dict):
    """Build a loader that scores every image of the custom test folder.

    The folder is not split. Masks are RGB and the label file supplies the
    color of each class. The evaluation resize is the same as validation.

    Args:
        environment: Training configuration. ``custom_test`` holds the folder,
            the color map, and the evaluation transforms.

    Returns:
        DataLoader | None: The full custom set, or None when it is not configured.
    """
    config = environment.get("custom_test")
    if not config:
        return None

    _, eval_transform = build_segmentation_transforms(None, config.get("augmentation"))
    dataset = DatasetBuilder.build({
        "type": "segmentation",
        "root": config["data_path"],
        "annotation_type": "semantic",
        "annotation_format": "rgb_mask",
        "image_dir": config.get("image_dir", "images"),
        "mask_dir": config.get("mask_dir", "masks"),
        "color_to_id": config["color_to_id"],
    })
    return DataLoader(
        ApplyTransform(dataset, eval_transform, target_type="mask"),
        batch_size=environment.get("batch_size") or 1,
        shuffle=False,
        num_workers=environment.get("num_workers", 0),
    )
def _build_postprocessors(config):
    """Build one processor per morphological operation to compare.

    A ``compare`` list scores each operation on its own. Without it, a single
    ``operations`` pipeline is scored as one post-processing.
    """
    if not config:
        return []

    compare = config.get("compare")
    if compare:
        shared = {
            key: value
            for key, value in config.items()
            if key not in {"compare", "operations", "name"}
        }
        processor_name = config.get("name", "morphology")
        return [
            (
                operation,
                build_postprocessor(
                    {"name": processor_name, "operations": [operation], **shared}
                ),
            )
            for operation in compare
        ]

    operations = config.get("operations")
    if not operations:
        return []
    if isinstance(operations, str):
        label = operations
    else:
        label = "_".join(operations)
    return [(label, build_postprocessor(config))]


def train(environment : EnvironmentConfig, verbosity : int = 1):
    """
    Train the model based on the provided environment.

    Args:
        environment (dict): The environment containing configurations and settings for training.
        verbosity (int): The verbosity level for logging. 0 = default, 1 = debug

    Returns:
        tuple: The training history and the test results.
    """
    
    ### Extract Hyperparameters and configurations from the environment
    
    BATCH_SIZE = environment.batch_size
    EPOCHS = environment.epochs
    DEVICE = environment.device
    USE_GRAD_CLIP = environment.use_grad_clip
    NUM_WORKERS = environment.num_workers

    ## Check if the device is available
    if DEVICE == "cuda" and not torch.cuda.is_available():
        print("CUDA is not available. Training on CPU.")
        DEVICE = "cpu"
    
    ## Setup the output_dir
    OUTPUT_DIR = environment.output_dir
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    LOG_DIR = os.path.join(OUTPUT_DIR, "logs")
    os.makedirs(LOG_DIR, exist_ok=True)
    VISU_DIR = os.path.join(OUTPUT_DIR, "visualizations")
    os.makedirs(VISU_DIR, exist_ok=True)
    
    
    ##
    ## Task Creation
    ##
    
    task_config = environment.task
    
    ### Create the task based on the configuration
    if verbosity > 0:
        print("[Init step 1/6] Task Building...", flush=True)
    task = TaskRegistry.build(task_config)
    if verbosity > 0:
        print("[Init step 1/6] Task Ready.", flush=True)
    
    ##
    ## Dataset Creation
    ##
    
    ## Create the dataset based on the configuration
    augmentation = environment.data_augmentation
    dataset_source = environment.dataset
    
    
    input_size = augmentation.get("input_size", (32, 32))
    if isinstance(input_size, list):
        input_size = tuple(input_size)
    
    ## Build the train and evaluation transforms based on the dataset type
    uses_joint_mask_transforms = (
        dataset_source.get("type") == "segmentation"
        or dataset_source.get("target_type") in {"segmentation", "mask"}
    )
    if uses_joint_mask_transforms:
        train_transform, eval_transform = build_segmentation_transforms(
            input_size,
            augmentation.get("train"),
            augmentation.get("validation"),
        )
    else:
        train_transform, eval_transform = build_split_transforms(
            input_size,
            augmentation.get("train"),
            augmentation.get("validation"),
        )
    
    dataset_config = {
        **environment.dataset,
        "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "train_transform": train_transform,
        "eval_transform": eval_transform,
    }
    
    ## Get the train, validation, and test dataloaders
    if verbosity > 0:
        print("[Init step 2/6] Dataloaders loading...", flush=True)
    if dataset_config.get("download", False):
        print(
            f"Préparation du dataset '{dataset_config.get('name', 'unnamed')}' "
            f"(téléchargement si nécessaire) dans "
            f"'{dataset_config.get('data_path', '')}'.",
            flush=True,
        )
    else:
        print(
            f"Chargement du dataset '{dataset_config.get('name', 'unnamed')}' "
            f"depuis '{dataset_config.get('data_path', '')}'.",
            flush=True,
        )

    train_dataloader, validation_dataloader, test_dataloader = (
        DataModuleBuilder.build(dataset_config).dataloaders()
    )
    if verbosity > 0:
        print("[Init step 2/6] DataLoaders ready.", flush=True)
    
    
    ##
    ## Model Creation
    ##
    
    ## Create the model based on the configuration
    if verbosity > 0:
        print("[Init step 3/6] Neural network loading and building...", flush=True)
    model_config : dict = environment.model
    
    ## Give the class information to a class-conditioned generative model.
    if isinstance(task, (DiffusionTask, VAETask, GANTask)) and task.class_conditioned:
        task.class_names = _dataset_class_names(train_dataloader.dataset)
        model_config = {**model_config, "num_classes": len(task.class_names)}
        if isinstance(task, VAETask):
            model_config["class_names"] = task.class_names
    
    model = ModelRegistry.build(model_config)
    if verbosity > 0:
        print("[Init step 3/6] Neural network ready.", flush=True)
    
    ##
    ## Optimizer, Scheduler and Callbacks Creation
    ##
    
    ## Create the optimizer
    if verbosity > 0:
        print("[Init step 4/6] Optimizer and scheduler initialization...", flush=True)
    optimizer_config = environment.optimizer
    
    ## One optimizer per parameter group (a GAN task returns one for each sub-network)
    optimizers = [
        OptimizerRegistry.build(optimizer_config, parameters=parameters)
        for parameters in task.parameter_groups(model)
    ]
    
    ## Create the schedulers if provided
    scheduler_config = environment.scheduler
    if scheduler_config:
        schedulers = [
            SchedulerRegistry.build(
                scheduler_config,
                optimizer=optimizer,
                loader=train_dataloader,
                epochs=EPOCHS,
            )
            for optimizer in optimizers
        ]
    else:
        schedulers = None
        
    if verbosity > 0:
        print("[Init step 4/6] Optimizer and scheduler ready.", flush=True)
    
    ## Create visualizers based on the configuration and the task metrics
    if verbosity > 0:
        print("[Init step 5/6] Preparation of metrics and callbacks...", flush=True)
    metric_names = [
        metric.metric_name
        for metric in (*task.train_metrics, *task.test_metrics)
    ]
    visualization = process_visualizers(
        environment.visualizers,
        metric_names,
    )
    
    ## Create callbacks. Mask examples land in the run output directory.
    callbacks = CallbackRegistry.build_all(
        environment.callbacks,
        visualizers=visualization,
        save_path=VISU_DIR,
    )
    if verbosity > 0:
        print("[Init step 5/6] Metrics and callbacks ready.", flush=True)
    
    
    ## Create the trainer
    if verbosity > 0:
        print("[Init step 6/6] Trainer Building...", flush=True)
    trainer = Trainer(
        model=model,
        task=task,
        optimizer=optimizers,
        scheduler=schedulers,
        train_loader=train_dataloader,
        val_loader=validation_dataloader,
        test_loader=test_dataloader,
        callbacks=callbacks,
        device=DEVICE,
        grad_clip=USE_GRAD_CLIP,
        epochs=EPOCHS
    )
    trainer.postprocessors = _build_postprocessors(environment.postprocess)
    
    
    ## Train the model
    if verbosity > 0:
        print(f"[TRAINING] Starting — {EPOCHS} epoch on {DEVICE}.", flush=True)
    TRAINING_HISTORY = trainer.fit()
    TRAINING_HISTORY.save_csv(LOG_DIR)

    ## Test the model on the test set and on the custom test set if provided
    TEST_RESULTS = trainer.test()
    #custom_loader = _build_custom_test_loader(environment)
    #if custom_loader is not None:
    #    TEST_RESULTS.update(trainer.test(custom_loader, prefix="final"))
    #TRAINING_HISTORY.save_csv(LOG_DIR)

    ## Return the history and the test results
    return TRAINING_HISTORY, TEST_RESULTS
