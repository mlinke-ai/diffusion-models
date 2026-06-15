from .scheduler import Scheduler
from ..utils import SMALL
import jax.numpy as jnp

class ConstantScheduler(Scheduler):
    def __init__(self, t_max, value=0.0275, min_clip=SMALL, scale=1.0):
        assert 0.0 <= value <= 1.0
        self.t_max = t_max
        self.value = value
        self.min_clip = min_clip
        self.scale = scale
        self.ts = jnp.linspace(0.0, 1.0, self.t_max, dtype=jnp.float32)
        self.g = jnp.full(t_max, value, dtype=jnp.float32)
        self.g_bar = jnp.cumprod(self.g)

    def _gamma(self, t):
        assert jnp.all(0.0 <= t)
        assert jnp.all(t <= 1.0)
        g = jnp.full(t.shape, self.value, dtype=jnp.float32)
        return g
