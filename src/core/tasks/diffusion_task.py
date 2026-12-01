from .base_task import BaseTask

class DiffusionTask(BaseTask):
    def __init__(self, scheduler):
        """Diffusion Task constructor function

        Args:
            scheduler (BaseScheduler): An instance of a scheduler that defines the diffusion process
        """
        self.scheduler = scheduler