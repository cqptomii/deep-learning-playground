from .ddpm import DDPM
from .schedules.noise_schedule import NoiseSchedule
import torch
from tqdm import tqdm

class DDIM(DDPM):
    
    def __init__(self, schedule : NoiseSchedule, eta : float = 0.0):
        super().__init__(schedule)
        self.eta = eta
        
   
    @torch.no_grad()
    def p_sample(self, batch_x_t, predicted_noise, batch_t, batch_s):
        """Method to estimate the probability p(x_s|x_t) using the DDIM sampling technique.
        
        Args:
            batch_x_t (_type_): The input batch data at time step t
            predicted_noise (_type_): The predicted noise for the input batch data at time step t
            batch_t (_type_): The time steps for each sample in the batch at time step t
            batch_s (_type_): The time steps for each sample in the batch at time step s (s could be t-1 or any other time step)

        Returns:
            _type_: The estimated batch data at time step s based on the DDIM sampling technique.
        """
        
        
        ## Extract the relevant constants for the calculation of p_theta(x_t-1, x_t)
        alphas_cumprod = self._extract(self.diffusion_constants['alphas_cumprod'], batch_x_t.shape, batch_t)
        sqrt_alphas_cumprod_t = self._extract(self.diffusion_constants['sqrt_alphas_cumprod'], batch_x_t.shape, batch_t)
        sqrt_one_minus_alphas_cumprod_t = self._extract(self.diffusion_constants['sqrt_one_minus_alphas_cumprod'], batch_x_t.shape, batch_t)
        
        ## Validate the batch_s values to ensure they are within the valid range
        if torch.any(batch_s < -1):
            raise ValueError("batch_s must contain valid timesteps or -1 for the final transition")
        
        ## Handle the case where batch_s contains -1 values, which indicates the final transition
        safe_batch_s = batch_s.clamp_min(0)
        alphas_cumprod_s = self._extract(self.diffusion_constants['alphas_cumprod'], batch_x_t.shape, safe_batch_s)
       
       
        ## Mask to identify the samples that are at the final transition (batch_s == -1)
        terminal_mask = (batch_s == -1).reshape(
            batch_x_t.shape[0], *((1,) * (len(batch_x_t.shape) - 1))
        )
        
        ## Adjust alphas_cumprod_s for the samples that are at the final transition
        ## For these samples, alphas_cumprod_s = 1 <=> Image without noise
        alphas_cumprod_s = torch.where(
            terminal_mask, torch.ones_like(alphas_cumprod_s), alphas_cumprod_s
        )
        sqrt_alphas_cumprod_t_s = torch.sqrt(alphas_cumprod_s)
        
        ## Calculate the mean for the sampling
        mean = sqrt_alphas_cumprod_t_s * (
            (batch_x_t - sqrt_one_minus_alphas_cumprod_t * predicted_noise)
            / sqrt_alphas_cumprod_t
        )

        
        
        ## Calculate the sigma factor for the DDIM sampling
        sigma_factor_a = torch.sqrt((1 - alphas_cumprod_s) / (1 - alphas_cumprod))
        sigma_factor_b = torch.sqrt(1 - (alphas_cumprod/alphas_cumprod_s))
        sigma = self.eta * sigma_factor_a * sigma_factor_b
        
        ## Calculate the direction term
        direction = torch.sqrt(torch.clamp(1 - alphas_cumprod_s - sigma**2, min=0.0)) * predicted_noise
        
        ## Random noise
        noise = torch.randn_like(batch_x_t)
        
        ## Calculate the predicted image at time step s
        predicted_image = (
            mean + direction + sigma * noise
        )
        
        return predicted_image
        
        
        
    def sampling(
        self,
        model,
        shape: torch.Size,
        device: str,
        sampling_steps: int = 50,
        *,
        class_labels: torch.Tensor | None = None,
    ):
        """Method to perform the DDIM sampling process to generate images from noise.
        
        Args:
            model (_type_): The diffusion model to perform the sampling
            shape (torch.Size): The shape of the input batch data
            device (str): The device to perform the sampling on
            sampling_steps (int): The number of steps to perform the sampling process
            class_labels: Optional class label for each generated image.
        Returns:
            _type_: The generated images after the DDIM sampling process
        """
        
        ## Select the time steps for the sampling process
        time_steps = torch.linspace(
            self.schedule.T -1,
            0,
            sampling_steps,
        ).long().tolist()
        
        ## Initialize the batch data at time step T with random noise
        batch_x_t = torch.randn(shape).to(device)
        model_kwargs = {"class_labels": class_labels.to(device)} if class_labels is not None else {}
        
        for i, t in enumerate(tqdm(time_steps, desc="Sampling", total=len(time_steps), unit="step")):
            batch_t = torch.full(
                (shape[0],), t, dtype=torch.long
            ).to(device)
            
            ## Select the next time step 
            if i + 1 < len(time_steps):
                s = time_steps[i + 1]
            else:
                s = -1
            
            batch_s = torch.full(
                (shape[0],), s, dtype=torch.long
            ).to(device)
            
            ## Perform the DDIM sampling step
            predicted_noise = model(batch_x_t, batch_t, **model_kwargs)
            batch_x_t = self.p_sample(batch_x_t, predicted_noise, batch_t, batch_s)
            
        return batch_x_t
