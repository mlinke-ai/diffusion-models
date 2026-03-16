from .scheduler import Scheduler
import jax.numpy as jnp

class CosineScheduler(Scheduler):
    def __init__(self, T, start_angle=0.008, end_angle=0.999):
        ts = jnp.linspace(0.0, 1.0, T + 1, dtype=jnp.float32)
        alphas_bar = jnp.cos((ts + start_angle) / (1.0 + start_angle) * jnp.pi / 2.0) ** 2
        alphas_bar = alphas_bar / alphas_bar[0]
        alphas = alphas_bar[1:] / alphas_bar[:-1]
        betas = 1.0 - alphas
        self.betas = jnp.clip(betas, 0.0, end_angle)
        self.alphas = jnp.cumprod(jnp.sqrt(1.0 - self.betas))
        self.sigmas = jnp.sqrt(1.0 - jnp.square(self.alphas))
        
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
        assert timeshifts.max() <= self.betas.shape[0], "Trying to access value out of range!"
        s = self.alphas[timeshifts, None, None, None] * images
        n = self.sigmas[timeshifts, None, None, None] * noise
        return s + n
        
    def remove_noise(self, images, timeshifts, noise):
        assert images.ndim == 4, "Input is not of shape BxHxWxC!"
        assert images.shape == noise.shape, "Noise must be of same shape as images!"
        assert timeshifts.ndim == 1, "Time shifts must be a vector!"
        assert timeshifts.shape[0] == images.shape[0], "Number of times hifts must be same as batch size!"
        assert timeshifts.max() <= self.betas.shape[0], "Trying to access value out of range!"
        return (images - noise * self.sigmas[timeshifts, None, None, None]) / self.alphas[timeshifts, None, None, None]
