from .learning_experiment import LearningExperiment

class VAEExperiment(LearningExperiment):
    
    def __init__(self):
        super().__init__("vae")