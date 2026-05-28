import jax

SMALL = 1e-8
IMAGE_SHAPE = (28, 28, 1)

def resize(x, sizes, method="linear"):
    assert x.ndim == 4, "Input is not of shape BxHxWxC!"
    assert x.ndim == len(sizes), "Sizes does not have same shape as input!"
    return jax.image.resize(x, sizes, method=method)