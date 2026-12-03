from .learning_experiment import LearningExperiment


class GANExperiment(LearningExperiment):
    
    def __init__(self):
        super().__init__("gan")