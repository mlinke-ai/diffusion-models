from .scheduler import Scheduler, SMALL
import jax.numpy as jnp

class LinearScheduler(Scheduler):
    def __init__(self, T, start_value=1e-4, end_value=0.055):
        self.betas = jnp.linspace(start_value, end_value, T, dtype=jnp.float32)
        self.alphas = 1.0 - self.betas
        self.alphas_bar = jnp.cumprod(self.alphas)
        
    def noise_step(self, images, timeshifts, noise):
        assert images.ndim == 4, "Input is not of shape BxHxWxC!"
        assert images.shape == noise.shape, "Noise must be of same shape as images!"
        assert timeshifts.ndim == 1, "Time shifts must be a vector!"
        assert timeshifts.shape[0] == images.shape[0], "Number of time shifts must be same as batch size!"
        assert timeshifts.max() <= self.betas.shape[0], "Trying to access value out of range!"
        s = jnp.sqrt(1.0 - self.betas[timeshifts, None, None, None]) * images
        n = jnp.sqrt(self.betas[timeshifts, None, None, None]) * noise
        return s + n
        
    def add_noise(self, images, timeshifts, noise):
        assert images.ndim == 4, "Input is not of shape BxHxWxC!"
        assert images.shape == noise.shape, "Noise must be of same shape as images!"
        assert timeshifts.ndim == 1, "Time shifts must be a vector!"
        assert timeshifts.shape[0] == images.shape[0], "Number of time shifts must be same as batch size!"
        assert timeshifts.max() <= self.alphas_bar.shape[0], "Trying to access values out of range!"
        s = jnp.sqrt(self.alphas_bar[timeshifts, None, None, None]) * images
        n = jnp.sqrt(1.0 - self.alphas_bar[timeshifts, None, None, None]) * noise
        return s + n
        
    def denoise_step(self, images, timeshifts, noise):
        assert images.ndim == 4, "Input is not of shape BxHxWxC!"
        assert images.shape == noise.shape, "Noise must be of same shape as images!"
        assert timeshifts.ndim == 1, "Time shifts must be a vector!"
        assert timeshifts.shape[0] == images.shape[0], "Number of time shifts must be same as batch size!"
        assert timeshifts.max() <= self.betas.shape[0], "Trying to access value out of range!"
        s = jnp.sqrt(1.0 - self.betas[timeshifts, None, None, None])
        n = jnp.sqrt(self.betas[timeshifts, None, None, None])
        return (images - noise * n) / (s + SMALL)
        
    def remove_noise(self, images, timeshifts, noise):
        assert images.ndim == 4, "Input is not of shape BxHxWxC!"
        assert images.shape == noise.shape, "Noise must be of same shape as images!"
        assert timeshifts.ndim == 1, "Time shifts must be a vector!"
        assert timeshifts.shape[0] == images.shape[0], "Number of time shifts must be same as batch size!"
        assert timeshifts.max() <= self.alphas_bar.shape[0], "Trying to access value out of range!"
        s = jnp.sqrt(self.alphas_bar[timeshifts, None, None, None])
        n = jnp.sqrt(1.0 - self.alphas_bar[timeshifts, None, None, None])
        return (images - noise * n) / (s + SMALL)
        
    def get_tau(self, m, t):
        assert t <= self.aplhas.bar_shape[0], f"Time shift not in range! Got {t=}, expected {self.alphas_bar.shape[0]=}."
        log_snr = jnp.log(self.alphas_bar / (1.0 - self.alphas_bar))
        log_snr_low = jnp.log(self.alphas_bar / (1.0 - self.alphas) * m ** 2)
        diff = jnp.abs(log_snr_low[t] - log_snr)
        return jnp.argmis(diff)
        
    def get_P(self, m, t):
        assert t <= self.alphas_bar.shape[0], f"Time shift not in range! Got {t=}, expected {self.alphas_bar.shape[0]=}."
        return self.alphas_bar[t] + (1.0 - self.alphas_bar[t]) / (m ** 2)
