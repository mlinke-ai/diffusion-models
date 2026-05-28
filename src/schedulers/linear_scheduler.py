from .scheduler import Scheduler
from ..utils import SMALL
import jax.numpy as jnp

class LinearScheduler(Scheduler):
    def __init__(self, t_max, start=1.0, end=0.0, min_clip=SMALL, scale=1.0):
        assert start <= 1.0
        assert end >= 0.0
        assert start > end
        self.t_max = t_max
        self.start = start
        self.end = end
        self.min_clip = min_clip
        self.scale = scale
        self.ts = jnp.linspace(0.0, 1.0, self.t_max, dtype=jnp.float32)
        self.g = self._gamma(self.ts)
        self.g_bar = jnp.cumprod(self.g)

    def _gamma(self, t):
        assert jnp.all(0.0 <= t)
        assert jnp.all(t <= 1.0)
        g = t * (self.end - self.start) + self.start
        return jnp.clip(g, self.min_clip, 1.0)
