from .ddpm import DDPM
from .schedules.noise_schedule import NoiseSchedule
import torch

class DDIM(DDPM):
    
    def __init__(self, scheduler : NoiseSchedule, eta : float = 0.0):
        super().__init__(scheduler)
        self.eta = eta
        
   
    @torch.no_grad()
    def p_sample(self, batch_x_t, predicted_noise, batch_t):
        
        ## Extract the relevant constants for the calculation of p_theta(x_t-1, x_t)
        
        
        ## Alphas cumprods
        alphas_cumprod = self._extract(self.diffusion_constants['alphas_cumprod'], batch_x_t.shape, batch_t)
        alphas_cumprod_prev = self._extract(self.diffusion_constants['alphas_cumprod_prev'], batch_x_t.shape, batch_t)

        sqrt_alphas_cumprod_t = self._extract(self.diffusion_constants['sqrt_alphas_cumprod'], batch_x_t.shape, batch_t)
        sqrt_alphas_cumprod_t_prev = self._extract(self.diffusion_constants['sqrt_alphas_cumprod_prev'], batch_x_t.shape, batch_t)
        sqrt_one_minus_alphas_cumprod_t = self._extract(self.diffusion_constants['sqrt_one_minus_alphas_cumprod'], batch_x_t.shape, batch_t)
        
        ## Calculate the mean 
        mean = sqrt_alphas_cumprod_t_prev * ( (batch_x_t - sqrt_one_minus_alphas_cumprod_t * predicted_noise) / sqrt_alphas_cumprod_t ) 
        
        ## Calculate the sigma factor for the DDIM sampling
        sigma_factor_a = torch.sqrt((1 - alphas_cumprod_prev) / (1 - alphas_cumprod))
        sigma_factor_b = torch.sqrt(1 - (alphas_cumprod/alphas_cumprod_prev))
        sigma = self.eta * sigma_factor_a * sigma_factor_b
        
        ## Calculate the direction term
        direction = torch.sqrt(torch.clamp(1 - alphas_cumprod_prev - sigma**2), min=0.0) * predicted_noise
        
        ## Random noise
        noise = torch.randn_like(batch_x_t)
        
        predicted_image = torch.zeros(batch_x_t.shape).to_device(batch_x_t.device)
        t_zero_index = (batch_t == torch.zeros(batch_t.shape).to(batch_x_t.device))
        
        ## Add noise to the predicted image based on the posterior variance and the time step
        predicted_image[~t_zero_index] = mean[~t_zero_index] + direction[~t_zero_index] + sigma[~t_zero_index] * noise[~t_zero_index]
        predicted_image[t_zero_index] = mean[t_zero_index]
        
        return predicted_image
        
        
        
        
        
        
        
        
        
        
        