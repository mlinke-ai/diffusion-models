from .scheduler import Scheduler
from ..utils import SMALL
import jax.numpy as jnp

class CosineScheduler(Scheduler):
    def __init__(self, t_max, ns=0.00002, ds=0.00025, min_clip=SMALL, scale=1.0):
        self.t_max = t_max
        self.ns = ns
        self.ds = ds
        self.min_clip = min_clip
        self.scale = scale
        self.ts = jnp.linspace(0.0, 1.0, self.t_max, dtype=jnp.float32)
        self.g = self._gamma(self.ts)
        self.g_bar = jnp.cumprod(self.g)

    def _gamma(self, t):
        assert jnp.all(0.0 <= t)
        assert jnp.all(t <= 1.0)
        return jnp.cos(((t + self.ns) / (1.0 + self.ds)) * jnp.pi / 2.0) ** 2
