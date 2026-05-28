import jax
import jax.numpy as jnp

class Action:
    def __init__(self):
        raise NotImplementedError()
        
    def __call__(self):
        raise NotImplementedError()
    
    def _get_keys(self, n=1):
        keys = jax.random.split(self.key, n + 1)
        self.key = keys[0]
        if n == 1:
            return keys[-1]
        return keys[1:]
