from abc import ABC, abstractmethod
import torch

class NoiseSchedule(ABC):


    def __init__(self, T : int):
        self.T = T

    def get_alpha_beta(self) -> dict:
        """ Method which return a dictionary containing the following Constants:
            - $ \beta_t $: betas
            - $ \alpha_t = 1 - \beta_t $: alphas
            - $ \bar{\alpha}_t = \prod_{s=1}^{t} (1 - \beta_s) $: alphas_cumprod
            - $ \bar{\alpha}_{t-1} = \prod_{s=1}^{t-1} (1 - \beta_s) $: alphas_cumprod_prev
            - $ \sqrt{\frac{1}{\alpha_t}} $: sqrt_recip_alphas
            - $ \sqrt{\bar{\alpha}_t} $: sqrt_alphas_cumprod
            - $ \sqrt{\bar{\alpha}_{t-1}} $: sqrt_alphas_cumprod_prev
            - $ \sqrt{1-\bar{\alpha}_t} $: sqrt_one_minus_alphas_cumprod
            - $ \tilde{\beta}_t = \beta_t\frac{1-\bar{\alpha}_{t-1}}{1-\bar{\alpha}_t} $: posterior_variance
        Returns:
            dict: A dictionary containing the computed constants.
        """
        
        betas = self.compute_betas()
        alphas = 1.0 - betas
        
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        # The leading one represents alpha_bar at t=-1, before the first noising step.
        alphas_cumprod_prev = torch.cat([
            torch.ones(1, device=betas.device), alphas_cumprod[:-1]
        ])
        
        sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
        sqrt_alphas_cumprod_prev = torch.sqrt(alphas_cumprod_prev)
        sqrt_recip_alphas = torch.sqrt(1.0 / alphas)
        
        sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)
        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        
        return {
            "betas": betas,
            "alphas": alphas,
            "alphas_cumprod": alphas_cumprod,
            "alphas_cumprod_prev": alphas_cumprod_prev,
            "sqrt_recip_alphas": sqrt_recip_alphas,
            "sqrt_alphas_cumprod": sqrt_alphas_cumprod,
            "sqrt_alphas_cumprod_prev": sqrt_alphas_cumprod_prev,
            "sqrt_one_minus_alphas_cumprod": sqrt_one_minus_alphas_cumprod,
            "posterior_variance": posterior_variance
        }
    
    
    @abstractmethod
    def compute_betas(self):
        """Method to calculate the beta scheduling at one index T
        Returns:
            torch.Tensor: A tensor containing the beta values for each time step
        """
        pass