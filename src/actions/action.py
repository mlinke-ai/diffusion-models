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

    def mean_pool(self, x, kernel=(1, 2, 2, 1), strides=(1, 2, 2, 1), padding="SAME"):
        assert x.ndim == 4, "Input is not of shape BxHxWxC!"
        assert x.ndim == len(kernel), "Kernel does not have same shape as input!"
        assert x.ndim == len(strides), "Strides does not have same shape as input!"
        y = jax.lax.reduce_window(x, init_value=0, computation=jax.lax.add, window_dimensions=kernel, window_strides=strides, padding=padding)
        return y / jnp.prod(jnp.array(kernel))

    def nn_resize(self, x, sizes, method="nearest"):
        assert x.ndim == 4, "Input is not of shape BxHxWxC!"
        assert x.ndim == len(sizes), "Sizes does not have same shape as input!"
        return jax.image.resize(x, sizes, method=method)
