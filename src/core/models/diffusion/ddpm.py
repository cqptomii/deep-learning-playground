from .schedules.noise_schedule import NoiseSchedule
import torch
from tqdm import tqdm
from typing import Mapping, Sequence

class DDPM:

    def __init__(self, schedule : NoiseSchedule, clip_x0 : Mapping[str, Sequence[float]] | None = None):
        """DDPM constructor

        Args:
            schedule (NoiseSchedule): schedule instance that defines the noise schedule for the diffusion process
            clip_x0: Optional mean and std of the training image normalization.
        """
        self.schedule = schedule
        self._device_constants = {}
        
        ## Compute the constants for the diffusion process based on the schedule
        self.diffusion_constants = schedule.get_alpha_beta()
        self._x0_bounds = None
        if clip_x0 is not None:
            self._x0_bounds = self._normalized_pixel_bounds(clip_x0)
            constants = self.diffusion_constants
            denominator = 1 - constants["alphas_cumprod"]
            coef_x0 = constants["betas"] * constants["sqrt_alphas_cumprod_prev"] / denominator
            # The final posterior mean equals the clean estimate exactly.
            coef_x0[0] = 1.0
            constants["posterior_mean_coef_x0"] = coef_x0
            constants["posterior_mean_coef_xt"] = (
                constants["alphas"].sqrt() * (1 - constants["alphas_cumprod_prev"])
                / denominator
            )

    @staticmethod
    def _normalized_pixel_bounds(normalization: Mapping[str, Sequence[float]]) -> torch.Tensor:
        """Compute the bounds for normalized pixels based on the training normalization mean and std."""
        ## Validate the input normalization dictionary
        if not isinstance(normalization, Mapping) or set(normalization) != {"mean", "std"}:
            raise ValueError("clip_x0 requires the training normalization mean and std.")
        
        mean = torch.as_tensor(normalization["mean"], dtype=torch.float32, device="cpu")
        std = torch.as_tensor(normalization["std"], dtype=torch.float32, device="cpu")
        
        if mean.ndim != 1 or mean.numel() == 0 or mean.shape != std.shape:
            raise ValueError("clip_x0 mean and std must be nonempty vectors of the same length.")
        
        if (std <= 0).any() or not torch.isfinite(std).all():
            raise ValueError("clip_x0 requires strictly positive, finite std.")
        
        bounds = torch.stack((-mean / std, (1 - mean) / std))
        
        if not torch.isfinite(bounds).all():
            raise ValueError("clip_x0 must produce finite bounds for normalized pixels.")
        
        return bounds
    
    def _extract(self, constant, x_shape, batch_t):
        """Extract the relevant information from the constant tensor

        Args:
            constant (torch.Tensor): The constant tensor from which to extract values
            x_shape (torch.Size): The shape of the input batch data
            batch_t (_type_): The time steps for each sample in the batch.
        """
        
        ## Get the shape of the input batch data
        batch_size = x_shape[0]
        
        ## Extract the relevant values from the constant tensor based on the time steps
        out = self._on_device(constant, batch_t.device).gather(0, batch_t)
        return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))

    def _on_device(self, constant: torch.Tensor, device: torch.device) -> torch.Tensor:
        cache_key = (constant.data_ptr(), device)
        device_constant = self._device_constants.get(cache_key)
        
        if device_constant is None:
            device_constant = constant.to(device)
            self._device_constants[cache_key] = device_constant
        
        return device_constant
    
    def forward(self, batch_x_0, batch_t, noise = None):
        """Forward method of the diffusion model

        Args:
            batch_x_0 (_type_): The input batch data
            batch_t (_type_): The time steps for each sample in the batch.
            noise (_type_, optional): The noise to be added to the input data. Defaults to None.
        """
        
        ## Generate the noise if not provided
        if noise is None:
            noise = torch.randn_like(batch_x_0)
        
        ## Extract alpha_t from the diffusion constants 
        sqrt_alphas_cumprod_t = self._extract(self.diffusion_constants['sqrt_alphas_cumprod'], batch_x_0.shape, batch_t)
        sqrt_one_minus_alphas_cumprod_t = self._extract(self.diffusion_constants['sqrt_one_minus_alphas_cumprod'], batch_x_0.shape, batch_t)
        
        return sqrt_alphas_cumprod_t * batch_x_0 + sqrt_one_minus_alphas_cumprod_t * noise

    def variational_bound_loss(self, batch_x_0, batch_x_t, predicted_noise, batch_t):
        """Estimate the DDPM variational bound for uniformly sampled timesteps.

        For ``t > 0``, the posterior and reverse-process variances are both
        fixed to the forward posterior variance. At ``t == 0``, use the
        continuous Gaussian decoder likelihood with variance ``beta_0``.
        """
        constants = self.diffusion_constants
        shape = batch_x_t.shape
        beta_t = self._extract(constants["betas"], shape, batch_t)
        alpha_t = self._extract(constants["alphas"], shape, batch_t)
        alpha_bar_t = self._extract(constants["alphas_cumprod"], shape, batch_t)
        alpha_bar_prev = self._extract(constants["alphas_cumprod_prev"], shape, batch_t)
        posterior_variance = self._extract(
            constants["posterior_variance"], shape, batch_t
        )

        predicted_x_0 = (
            batch_x_t
            - self._extract(
                constants["sqrt_one_minus_alphas_cumprod"], shape, batch_t
            ) * predicted_noise
        ) / self._extract(constants["sqrt_alphas_cumprod"], shape, batch_t)

        if self._x0_bounds is not None:
            bounds = self._on_device(self._x0_bounds, batch_x_t.device)
            channels = bounds.size(1)
            if len(shape) < 2 or channels not in (1, shape[1]):
                raise ValueError(
                    "clip_x0 mean and std must have one value or one per image channel."
                )
            lower, upper = bounds.view(
                2, 1, channels, *((1,) * (len(shape) - 2))
            )
            predicted_x_0 = predicted_x_0.clamp(lower, upper)

        denominator = 1 - alpha_bar_t
        posterior_mean = (
            beta_t * alpha_bar_prev.sqrt() / denominator * batch_x_0
            + alpha_t.sqrt() * (1 - alpha_bar_prev) / denominator * batch_x_t
        )
        reverse_mean = (
            beta_t * alpha_bar_prev.sqrt() / denominator * predicted_x_0
            + alpha_t.sqrt() * (1 - alpha_bar_prev) / denominator * batch_x_t
        )

        zero_timestep = batch_t == 0
        safe_variance = torch.where(
            zero_timestep.reshape(-1, *((1,) * (len(shape) - 1))),
            torch.ones_like(posterior_variance),
            posterior_variance,
        )
        kl = 0.5 * (posterior_mean - reverse_mean).square() / safe_variance
        kl = kl.flatten(start_dim=1).sum(dim=1)

        decoder_variance = self._extract(constants["betas"], shape, batch_t)
        decoder_nll = (
            0.5 * (batch_x_0 - reverse_mean).square() / decoder_variance
            + 0.5 * torch.log(2 * torch.pi * decoder_variance)
        )
        decoder_nll = decoder_nll.flatten(start_dim=1).sum(dim=1)

        per_sample_vlb = torch.where(zero_timestep, decoder_nll, kl)
        return self.schedule.T * per_sample_vlb.mean()
        

    @torch.no_grad()
    def p_sample(self, batch_x_t, predicted_noise, batch_t):
        """Calculate the probability p_theta(x_t-1, x_t) which is represented as A Gaussian distribution

        Args:
            batch_x_t (_type_): the input batch data at time step t
            predicted_noise (_type_): The predicted noise for the input batch data at time step t
            batch_t (_type_): the time steps for each sample in the batch.
        """
        
        ## Extract the constants for the calculation of p_theta(x_t-1, x_t)
        constants = self.diffusion_constants
        shape = batch_x_t.shape
        sqrt_one_minus_alpha_bar = self._extract(
            constants["sqrt_one_minus_alphas_cumprod"], shape, batch_t
        )
        
        ## Calculate the mean of the Gaussian distribution
        if self._x0_bounds is None:
            beta_t = self._extract(constants["betas"], shape, batch_t)
            sqrt_recip_alpha = self._extract(constants["sqrt_recip_alphas"], shape, batch_t)
            mean = sqrt_recip_alpha * (
                batch_x_t - beta_t * predicted_noise / sqrt_one_minus_alpha_bar
            )
        else:
            bounds = self._on_device(self._x0_bounds, batch_x_t.device)
            channels = bounds.size(1)
            if len(shape) < 2 or channels not in (1, shape[1]):
                raise ValueError("clip_x0 mean and std must have one value or one per image channel.")
            lower, upper = bounds.view(2, 1, channels, *((1,) * (len(shape) - 2)))

            # Recover and bound the clean estimate before computing the posterior mean.
            sqrt_alpha_bar = self._extract(constants["sqrt_alphas_cumprod"], shape, batch_t)
            estimated_x0 = (batch_x_t - sqrt_one_minus_alpha_bar * predicted_noise) / sqrt_alpha_bar
            clean = estimated_x0.clamp(lower, upper)
            coef_x0 = self._extract(constants["posterior_mean_coef_x0"], shape, batch_t)
            coef_xt = self._extract(constants["posterior_mean_coef_xt"], shape, batch_t)
            mean = coef_x0 * clean + coef_xt * batch_x_t

        ## Create a tensor to hold the predicted images
        predicted_image = torch.zeros(batch_x_t.shape).to(batch_x_t.device)
        
        ## Get the indices where batch_t is zero to avoid to add noise into the final image
        t_zero_index = (batch_t == torch.zeros(batch_t.shape).to(batch_x_t.device))

        ## Extract the posterior variance for the calculation of p_theta(x_t-1, x_t)
        posterior_variance_t = self._extract(self.diffusion_constants['posterior_variance'], batch_x_t.shape, batch_t)
        noise = torch.randn_like(batch_x_t)
        
        ## Add noise to the predicted image based on the posterior variance and the time step
        predicted_image[~t_zero_index] = mean[~t_zero_index] + torch.sqrt(posterior_variance_t[~t_zero_index]) * noise[~t_zero_index]
        ## For the image at t=0, we just take the mean value
        predicted_image[t_zero_index] = mean[t_zero_index]
        
        return predicted_image
    
    def sampling(
        self,
        model,
        shape: torch.Size,
        device: str,
        *,
        class_labels: torch.Tensor | None = None,
    ):
        """Sampling method to generate images from the diffusion model

        Args:
            model (_type_): The model used to predict the noise for the input batch data
            shape (torch.Size): The shape of the input batch data
            device (str): The device on which the tensors are located
            class_labels: Optional class label for each generated image.
        """
        
        ## Initialize the batch data with random noise
        batch_x_t = torch.randn(shape).to(device)
        model_kwargs = {"class_labels": class_labels.to(device)} if class_labels is not None else {}
        
        ## Iterate over the time steps in reverse order to generate images
        for t in tqdm(reversed(range(0, self.schedule.T)), desc="Sampling", total=self.schedule.T, unit="step"):
            batch_t = torch.full((shape[0],), t, dtype=torch.long).to(device)
            
            ## Predict the noise for the current batch data using the model
            predicted_noise = model(batch_x_t, batch_t, **model_kwargs)
            
            ## Calculate p_theta(x_t-1, x_t) to get the predicted image at time step t-1
            batch_x_t = self.p_sample(batch_x_t, predicted_noise, batch_t)
        
        return batch_x_t
