from .noise_schedule import NoiseSchedule
import torch 


class CosineScheduler(NoiseSchedule):
    
    
    def __init__(self, s : float, T : int):
        """Cosine Scheduling constructor function

        Args:
            s (float): The scaling factor for the cosine function
            T (int): The total number of time steps in the diffusion process
        """
        self.s = s
        self.T = T
    
    def compute_alpha(self):
        """Method to calculate the current Beta at the step `t` using a cosine schedule
        """
        ## Create a tensor of time steps from 0 to T
        x = torch.linspace(0, self.T, self.T + 1)
        
        ## Compute the cumulative product of alphas using the cosine schedule
        cumprod = torch.cos( ((x/self.T) + self.s) / (1 + self.s) * torch.pi *0.5 ) ** 2
        alphas_cumprod = cumprod / cumprod[0]
        
        ## Compute the betas from the cumulative product of alphas
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        
        return torch.clip(betas, 0.0001, 0.9999)