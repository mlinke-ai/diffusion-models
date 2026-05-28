import jax.numpy as jnp
from ..utils import SMALL

class Scheduler:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError()

    def _gamma(self, t):
        raise NotImplementedError()

    def add_noise(self, images, timeshifts, noise):
        assert images.ndim == 4, "Input is not of shape BxHxWxC!"
        assert images.shape == noise.shape, "Noise must be of same shape as images!"
        assert timeshifts.ndim == 1, "Time shifts must be a vector!"
        assert timeshifts.shape[0] == images.shape[0], "Number of time shifts must be same as batch size!"
        assert timeshifts.max() <= self.t_max, "Trying to access values out of range!"
        g = self.gamma_bar(timeshifts)
        s = jnp.sqrt(g) * self.scale * images
        n = jnp.sqrt(1.0 - g) * noise
        return s + n

    def remove_noise(self, images, timeshifts, noise):
        assert images.ndim == 4, "Input is not of shape BxHxWxC!"
        assert images.shape == noise.shape, "Noise must be of same shape as images!"
        assert timeshifts.ndim == 1, "Time shifts must be a vector!"
        assert timeshifts.shape[0] == images.shape[0], "Number of time shifts must be same as batch size!"
        assert timeshifts.max() <= self.t_max, "Trying to access value out of range!"
        g = self.gamma_bar(timeshift)
        s = jnp.sqrt(g)
        n = jnp.sqrt(1.0 - g)
        return (self.scale * images - noise * n) / (s + SMALL)

    def denoise_step(self, images, timeshifts, noise):
        assert images.ndim == 4, "Input is not of shape BxHxWxC!"
        assert images.shape == noise.shape, "Noise must be of same shape as images!"
        assert timeshifts.ndim == 1, "Time shifts must be a vector!"
        assert timeshifts.shape[0] == images.shape[0], "Number of time shifts must be same as batch size!"
        assert timeshifts.max() <= self.t_max, "Trying to access value out of range!"
        g = self.gamma(timeshifts)
        s = jnp.sqrt(g)
        n = jnp.sqrt(1.0 - g)
        return (self.scale * images - noise * n) / (s + SMALL)

    def gamma(self, t, shape=(-1, 1, 1, 1)):
        assert t.max() <= self.t_max, "Trying to access value out of range!"
        return jnp.clip(self.g[t], self.min_clip, 1.0).reshape(*shape)
        
    def gamma_bar(self, t, shape=(-1, 1, 1, 1)):
        assert t.max() <= self.t_max, "Trying to access value out of range!"
        return jnp.clip(self.g_bar[t], self.min_clip, 1.0).reshape(*shape)

    def get_tau(self, m, t):
        assert t <= self.alphas_bar.shape[0], f"Time shift not in range! Got {t=}, expected {self.alphas_bar.shape[0]=}."
        log_snr = jnp.log(self.alphas_bar / (1.0 - self.alphas_bar))
        log_snr_low = jnp.log(self.alphas_bar / (1.0 - self.alphas) * m ** 2)
        diff = jnp.abs(log_snr_low[t] - log_snr)
        return jnp.argmin(diff)

    def get_P(self, m, t):
        assert t <= self.alphas_bar.shape[0], f"Time shift not in range! Got {t=}, expected {self.alphas_bar.shape[0]=}."
        return self.alphas_bar[t] + (1.0 - self.alphas_bar[t]) / (m ** 2)
