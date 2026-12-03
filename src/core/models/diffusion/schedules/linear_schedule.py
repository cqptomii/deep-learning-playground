from .noise_schedule import NoiseSchedule
import numpy as np


class LinearSchedule(NoiseSchedule):
    
    def __init__(self, beta_start : float = 0.0001, beta_end : float = 0.02, T : int = 1000):
        """Linear Scheduling constructor function

        Args:
            beta_start (float): The starting value of beta at time step 0
            beta_end (float): The ending value of beta at time step T
            T (int): The total number of time steps in the diffusion process
        """
        super().__init__(T)
        self.beta_start = beta_start
        self.beta_end = beta_end
        
        
    def compute_betas(self):
        """Method to calculate the beta scheduling at one index T
        Returns:
            torch.Tensor: A tensor containing the beta values for each time step
        """
        ## Create a linear schedule for beta values from beta_start to beta_end over T time steps
        beta_t = np.linspace(self.beta_start, self.beta_end, self.T)
        return beta_t