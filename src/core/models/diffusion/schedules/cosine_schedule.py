from .noise_schedule import NoiseSchedule
import torch 


class CosineSchedule(NoiseSchedule):
    
    
    def __init__(self, s : float = 0.008, T : int = 1000):
        """Cosine Scheduling constructor function

        Args:
            s (float): The scaling factor for the cosine function
            T (int): The total number of time steps in the diffusion process
        """
        super().__init__(T)
        self.s = s
    
    def compute_betas(self):
        """Method to calculate the beta scheduling at one index T
        """
        ## Create a tensor of time steps from 0 to T
        x = torch.linspace(0, self.T, self.T + 1)
        
        ## Compute the cumulative product of alphas using the cosine schedule
        cumprod = torch.cos( ((x/self.T) + self.s) / (1 + self.s) * torch.pi *0.5 ) ** 2
        alphas_cumprod = cumprod / cumprod[0]
        
        ## Compute the betas from the cumulative product of alphas
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        
        return torch.clip(betas, 0.0001, 0.9999)