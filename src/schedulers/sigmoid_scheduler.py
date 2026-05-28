from .scheduler import Scheduler
from ..utils import SMALL
import jax.numpy as jnp

class SigmoidScheduler(Scheduler):
    def __init__(self, t_max, start=-0.5, end=0.5, tau=0.1, min_clip=SMALL, scale=1.0):
        self.t_max = t_max
        self.start = start
        self.end = end
        self.tau = tau
        self.min_clip = min_clip
        self.scale = scale
        self.ts = jnp.linspace(0.0, 1.0, self.t_max, dtype=jnp.float32)
        self.g = self._gamma(self.ts)
        self.g_bar = jnp.cumprod(self.g)

    def _gamma(self, t):
        assert jnp.all(0.0 <= t)
        assert jnp.all(t <= 1.0)
        def sigmoid(x):
            return 1.0 / (1.0 + jnp.exp(-x))
        v_start = sigmoid(self.start / self.tau)
        v_end = sigmoid(self.end / self.tau)
        output = (-sigmoid((t * (self.end - self.start) + self.start) / self.tau) + v_end) / (v_end - v_start)
        return jnp.clip(output, self.min_clip, 1.0)
