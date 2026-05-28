from flax import nnx
import jax
import jax.numpy as jnp
import math
from .utils import *

class ResNet(nnx.Module):
    def __init__(self, in_features, out_features, depth, rngs):
        self.group_norm_1 = nnx.GroupNorm(in_features, rngs=rngs)
        self.group_norm_2 = nnx.GroupNorm(out_features, rngs=rngs)
        self.conv_1 = nnx.Conv(in_features, out_features, kernel_size=(3, 3), padding="SAME", rngs=rngs)
        self.conv_2 = nnx.Conv(out_features, out_features, kernel_size=(3, 3), padding="SAME", rngs=rngs)
        self.dense = nnx.Linear(depth, out_features, rngs=rngs)
        self.conv_3 = nnx.Conv(in_features, out_features, kernel_size=(1, 1), padding="SAME", rngs=rngs)
        
    def __call__(self, x, ct):
        assert x.ndim == 4, "Input is not of shape BxHxWxC!"
        assert x.shape[0] == ct.shape[0], "Number of conditions does not match batch size!"
        h = self.group_norm_1(x)
        h = nnx.swish(h)
        h = self.conv_1(h)
        h += self.dense(ct)[:, None, None, :]
        h = self.group_norm_2(h)
        h = nnx.swish(h)
        h = self.conv_2(h)
        if x.shape != h.shape:
            x = self.conv_3(x)
        return x + h
        
class Attention(nnx.Module):
    def __init__(self, num_features, rngs, num_heads=16, head_dim=32):
        self.rms_norm = nnx.RMSNorm(num_features, rngs=rngs)
        self.q_map = nnx.LinearGeneral(num_features, (num_heads, head_dim), axis=-1, use_bias=False, rngs=rngs)
        self.k_map = nnx.LinearGeneral(num_features, (num_heads, head_dim), axis=-1, use_bias=False, rngs=rngs)
        self.v_map = nnx.LinearGeneral(num_features, (num_heads, head_dim), axis=-1, use_bias=False, rngs=rngs)
        self.out_map = nnx.LinearGeneral((num_heads, head_dim), num_features, axis=(-2, -1), use_bias=False, rngs=rngs)
        
    def __call__(self, x):
        assert x.ndim == 4, "Input is not of shape BxHxWxC!"
        h = self.rms_norm(x)
        q = self.q_map(h)
        k = self.k_map(h)
        v = self.v_map(h)
        h = nnx.dot_product_attention(q, k, v, deterministic=True)
        p = self.out_map(h)
        assert x.shape == p.shape, "Attention map has not same shape as input!"
        return x + p
        
class Downsample(nnx.Module):
    def __init__(self, num_features, rngs):
        self.layer = nnx.Conv(num_features, num_features, kernel_size=(3, 3), strides=2, padding="SAME", rngs=rngs)
        
    def __call__(self, x):
        assert x.ndim == 4, "Input is not of shape BxHxWxC!"
        return self.layer(x)
        
class Upsample(nnx.Module):
    def __init__(self, num_features, rngs):
        self.layer = nnx.Conv(num_features, num_features, kernel_size=(3, 3), padding="SAME", rngs=rngs)
        
    def __call__(self, x):
        assert x.ndim == 4, "Input is not of shape BxHxWxC!"
        B, H, W, C = x.shape
        y = resize(x, (B, H * 2, W * 2, C), method="nearest")
        return self.layer(y)
        
class TimeshiftEmbedding(nnx.Module):
    def __init__(self, depth, alpha=10_000):
        assert depth % 2 == 0, "Currently, the `depth` parameter must be an even number!"
        self.depth = depth
        self.alpha = alpha
        
    def __call__(self, t):
        assert t.ndim == 1, "Time shifts must be a vector!"
        emb = jnp.log(self.alpha) / (self.depth // 2 - 1)
        emb = jnp.exp(-emb * jnp.arange(self.depth // 2, dtype=jnp.float32))
        emb = t[:, None] * emb[None, :]
        emb = jnp.concatenate((jnp.sin(emb), jnp.cos(emb)), axis=-1)
        return emb
        
class ConditionEmbedding(nnx.Module):
    def __init__(self, num_classes, num_features, rngs):
        self.num_classes = num_classes
        self.layer = nnx.Linear(in_features=num_classes, out_features=num_features, rngs=rngs)
        
    def __call__(self, c):
        assert c.ndim == 1, "Conditions must be a vector!"
        return self.layer(nnx.one_hot(c, self.num_classes))
        
class ImageEmbedding(nnx.Module):
    def __init__(self, intermediate, num_features, rngs):
        assert len(intermediate) == 3, "Intermediate dimensions must be of shape HxWxC!"
        self.intermediate = intermediate
        self.conv_1 = nnx.Conv(in_features=1, out_features=intermediate[-1], kernel_size=(3, 3), padding="SAME", rngs=rngs)
        self.conv_2 = nnx.Conv(in_features=intermediate[-1], out_features=intermediate[-1], kernel_size=(3, 3), strides=2, padding="SAME", rngs=rngs)
        self.linear = nnx.LinearGeneral(in_features=intermediate, out_features=num_features, axis=(1, 2, 3), rngs=rngs)

    def __call__(self, x):
        assert x.ndim == 4, "Input must be of shape BxHxWxC!"
        assert x.shape[-1] == 1, "Input must have only one channel!"
        y = self.conv_1(x)
        y = self.conv_2(y)
        _, H, W, _ = y.shape
        h_kernel = math.ceil(H / self.intermediate[0])
        w_kernel = math.ceil(W / self.intermediate[1])
        h_padding = self.intermediate[0] - (H % self.intermediate[0])
        w_padding = self.intermediate[1] - (W % self.intermediate[1])
        t_padding = h_padding // 2
        b_padding = h_padding - t_padding
        l_padding = w_padding // 2
        r_padding = w_padding - l_padding
        y = nnx.avg_pool(y, (h_kernel, w_kernel), (h_kernel, w_kernel), padding=[(t_padding, b_padding), (l_padding, r_padding)])
        y = self.linear(y)
        return y

class DownBlock(nnx.Module):
    def __init__(self, in_features, out_features, depth, rngs, final=False):
        def noop(x):
            return x
        self.resnet_1 = ResNet(in_features, in_features, depth, rngs)
        self.resnet_2 = ResNet(in_features, out_features, depth, rngs)
        self.resnet_3 = ResNet(in_features, in_features, depth, rngs)
        self.resnet_4 = ResNet(in_features, out_features, depth, rngs)
        self.attention = Attention(out_features, rngs)
        if final:
            self.final = noop
        else:
            self.final = Downsample(out_features, rngs)
        
    def __call__(self, x, ct, b):
        assert x.ndim == 4, "Input is not of shape BxHxWxC!"
        r1 = self.resnet_1(x, ct) + self.resnet_3(x, b)
        r2 = self.attention(self.resnet_2(r1, ct) + self.resnet_4(r1, b))
        d = self.final(r2)
        return d, (r1, r2)
        
class UpBlock(nnx.Module):
    def __init__(self, in_features, out_features, residual_features, depth, rngs, final=False):
        def noop(x):
            return x
        assert len(residual_features) == 2, "Upsampling block requires two incoming residual connections!"
        self.resnet_1 = ResNet(in_features + residual_features[0], in_features, depth, rngs)
        self.resnet_2 = ResNet(in_features + residual_features[1], out_features, depth, rngs)
        self.resnet_3 = ResNet(in_features + residual_features[0], in_features, depth, rngs)
        self.resnet_4 = ResNet(in_features + residual_features[1], out_features, depth, rngs)
        self.attention = Attention(out_features, rngs)
        if final:
            self.final = noop
        else:
            self.final = Upsample(out_features, rngs)
        
    def __call__(self, x, ct, b, r):
        assert x.ndim == 4, "Input is not of shape BxHxWxC!"
        assert len(r) == 2, "Upsampling block requires two incoming residual connections!"
        assert x.ndim == r[0].ndim, "First residual connection must have same dimensionality as input!"
        assert x.ndim == r[1].ndim, "Second residual connection must have same dimensionality as input!"
        assert x.shape[:-1] == r[0].shape[:-1], f"First residual connection must have same shape as input! Got {r[0].shape[:-1]}, expected {x.shape[:-1]}."
        assert x.shape[:-1] == r[1].shape[:-1], f"Second residual connection must have same shape as input! Got {r[1].shape[:-1]}, expected {x.shape[:-1]}."
        c = jnp.concatenate((x, r[0]), axis=-1)
        u1 = self.resnet_1(c, ct) + self.resnet_3(c, b)
        c = jnp.concatenate((u1, r[1]), axis=-1)
        u2 = self.attention(self.resnet_2(c, ct) + self.resnet_4(c, b))
        u3 = self.final(u2)
        return u3

class DiffusionUNet(nnx.Module):
    def __init__(self, rngs=nnx.Rngs(0)):
        self.temp_embed = TimeshiftEmbedding(512)
        self.dense_1 = nnx.Linear(in_features=512, out_features=512, rngs=rngs)
        self.dense_2 = nnx.Linear(in_features=512, out_features=512, rngs=rngs)
        self.cond_embed = ConditionEmbedding(num_classes=11, num_features=512, rngs=rngs)
        self.dense_3 = nnx.Linear(in_features=512, out_features=512, rngs=rngs)
        self.dense_4 = nnx.Linear(in_features=512, out_features=512, rngs=rngs)
        self.imag_embed = ImageEmbedding(intermediate=(8, 8, 512), num_features=512, rngs=rngs)
        self.dense_5 = nnx.Linear(in_features=512, out_features=512, rngs=rngs)
        self.dense_6 = nnx.Linear(in_features=512, out_features=512, rngs=rngs)
        self.conv_1 = nnx.Conv(in_features=1, out_features=128, kernel_size=(3, 3), padding="SAME", rngs=rngs)
        self.ds_block_1 = DownBlock(in_features=128, out_features=128, depth=512, rngs=rngs)
        self.ds_block_2 = DownBlock(in_features=128, out_features=256, depth=512, rngs=rngs)
        self.ds_block_3 = DownBlock(in_features=256, out_features=256, depth=512, final=True, rngs=rngs)
        self.resnet_1 = ResNet(in_features=256, out_features=256, depth=512, rngs=rngs)
        self.attention = Attention(num_features=256, rngs=rngs)
        self.resnet_2 = ResNet(in_features=256, out_features=256, depth=512, rngs=rngs)
        self.us_block_1 = UpBlock(in_features=256, out_features=256, residual_features=(256, 256), depth=512, rngs=rngs)
        self.us_block_2 = UpBlock(in_features=256, out_features=128, residual_features=(256, 128), depth=512, rngs=rngs)
        self.us_block_3 = UpBlock(in_features=128, out_features=128, residual_features=(128, 128), depth=512, final=True, rngs=rngs)
        self.conv_2 = nnx.Conv(in_features=128, out_features=128, kernel_size=(3, 3), padding="SAME", rngs=rngs)
        self.resnet_3 = ResNet(in_features=256, out_features=128, depth=512, rngs=rngs)
        self.normalize = nnx.GroupNorm(num_features=128, rngs=rngs)
        self.conv_3 = nnx.Conv(in_features=128, out_features=1, kernel_size=(3, 3), padding="SAME", rngs=rngs)
        
    def __call__(self, images, timeshifts, conditions, bases):
        assert images.ndim == 4, "Input is not of shape BxHxWxC!"
        assert images.shape[-1] == 1, "Images must have one channel!"
        assert timeshifts.ndim == 1, "Time shifts must be a vector!"
        assert timeshifts.shape[0] == images.shape[0], "Number of time shifts must be same as batch size!"
        assert conditions.ndim == 1, "Conditions must be a vector!"
        assert conditions.shape[0] == images.shape[0], "Number of conditions must be same as batch size!"
        assert bases.ndim == 4, "Bases is not of shape BxHxWxC!"
        assert bases.shape[0] == images.shape[0], "Number of bases must be same as batch size!"
        # temporal shift embedding
        t1 = self.temp_embed(timeshifts)
        t2 = nnx.gelu(self.dense_1(t1))
        t3 = nnx.gelu(self.dense_2(t2))
        # condition embedding
        c1 = self.cond_embed(conditions)
        c2 = nnx.gelu(self.dense_3(c1))
        c3 = nnx.gelu(self.dense_4(c2))
        ct = t3 + c3
        # bases embedding
        b1 = self.imag_embed(bases)
        b2 = nnx.gelu(self.dense_5(b1))
        b3 = nnx.gelu(self.dense_6(b2))
        # image variance normalization
        i = images / images.std(axis=(1, 2, 3), keepdims=True)
        # downsampling
        d1 = self.conv_1(i)
        d2, (r1, r2) = self.ds_block_1(d1, ct, b3)
        d3, (r3, r4) = self.ds_block_2(d2, ct, b3)
        d4, (r5, r6) = self.ds_block_3(d3, ct, b3)
        # middle
        m1 = self.resnet_1(d4, ct)
        m2 = self.attention(m1)
        m3 = self.resnet_2(m2, ct)
        # upsampling
        u1 = self.us_block_1(m3, ct, b3, (r6, r5))
        u2 = self.us_block_2(u1, ct, b3, (r4, r3))
        u3 = self.us_block_3(u2, ct, b3, (r2, r1))
        # end
        e1 = self.conv_2(u3)
        e2 = self.resnet_3(jnp.concatenate((e1, d1), axis=-1), ct)
        e3 = self.normalize(e2)
        e4 = nnx.swish(e3)
        e5 = self.conv_3(e4)
        #jax.debug.print("output has NaNs: {}", jax.any(jnp.isnan(e5)))
        return e5
