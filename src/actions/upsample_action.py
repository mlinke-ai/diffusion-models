from .action import Action
from ..schedulers import *
from ..utils import *
from ..model import DiffusionUNet
from flax import nnx
import orbax.checkpoint as ocp
import datetime
import tqdm
import jax
import jax.numpy as jnp
import math
import matplotlib.pyplot as plt

class UpsampleAction(Action):
    def __init__(self, args, logger):
        self.args = args
        self.args.model = self.args.model / "sampler"
        self.logger = logger
        match self.args.scheduler:
            case "constant":
                self.noise_scheduler = ConstantScheduler(self.args.max_timeshift, **self.args.scheduler_args)
            case "linear":
                self.noise_scheduler = LinearScheduler(self.args.max_timeshift, **self.args.scheduler_args)
            case "cosine":
                self.noise_scheduler = CosineScheduler(self.args.max_timeshift, **self.args.scheduler_args)
            case "sigmoid":
                self.noise_scheduler = SigmoidScheduler(self.args.max_timeshift, **self.args.scheduler_args)
            case _:
                raise ValueError(f"A scheduler with name {self.args.scheduler} is unknown!")
        self.key = jax.random.key(int(datetime.datetime.now().timestamp()) if args.seed == -1 else args.seed)
        self.rngs = nnx.Rngs(self.key)
        self.logger.info(f"Restore model parameters from checkpoint '{self.args.model}'.")
        self.model = DiffusionUNet(self.rngs)
        if self.args.model.exists():
            graphdef, state = nnx.split(self.model)
            self.ckp_opts = ocp.CheckpointManagerOptions()
            self.ckp_manager = ocp.CheckpointManager(self.args.model / "state", options=self.ckp_opts)
            restored_state = self.ckp_manager.restore(self.ckp_manager.latest_step(), args=ocp.args.StandardRestore(state))
            self.model = nnx.merge(graphdef, restored_state)
            num_params = sum(x.size for x in jax.tree.leaves(restored_state))
            self.logger.info(f"Successfully restored {num_params} from model checkpoint.")
        else:
            self.logger.error(f"Model checkpoint at '{self.args.model}' does not exist.")
            raise NameError(f"Model checkpoint at '{self.args.model}' does not exist.")
    
    def __call__(self, conditions=None, noise=None, scale=None, save_fig=True):
        self.looger.info("Upsample from model")
        self.model.eval()
        base_shape = IMAGE_SHAPE
        target_shape = (IMAGE_SHAPE[0] * self.args.scale, IMAGE_SHAPE[1] * self.args.scale, 1)
        if conditions is None:
            conditions = jnp.array(self.args.conditions)
        if noise is None:
            n_key = self._get_keys(1)
            if self.args.same_noise:
                n = jax.random.normal(n_key, (1, *target_shape))
                target_noisy = jnp.tile(n, (conditions.shape[0], 1, 1, 1))
            else:
                target_noisy = jax.random.normal(n_key, (conditions.shape[0], *target_shape))
        else:
            assert noise.shape[1:] == target_shape, "Shape of noise does not match image shape!"
            assert noise.shape[0] == conditions.shape[0], "Number of noisy images does not match number of conditions!"
            target_noisy = noise.copy()
        subsamples = target_noisy[0].copy().reshape(-1, *(target_noisy.shape[1:]))
        for t in tqdm.tqdm(range(self.args.max_timeshift, 0, -1), unit="step", disable=self.args.verbose != 2):
            target_timeshifts = jnp.full(conditions.shape[0], t, dtype=jnp.int32)
            target_pred_noise = _sample_step(self.model, target_noisy, target_timeshifts, conditions, jnp.zeros_like(target_noisy))
            base_noisy = nnx.avg_pool(target_noisy, (self.args.scale, self.args.scale), (self.args.scale, self.args.scale)) / jnp.sqrt(self.noise_scheduler.get_P(self.args.scale, 1))
            base_timeshifts = jnp.full(conditions.shape[0], self.noise_scheduler.get_tau(self.args.scale, t), dtype=jnp.int32)
            base_pred_noise = _sample_step(self.model, base_noisy, base_timeshifts, conditions, jnp.zeros_like(base_noisy)) / self.args.scale
            noise_diff = base_pred_noise - nnx.avg_pool(target_pred_noise, (self.args.scale, self.args.scale), (self.args.scale, self.args.scale))
            w_t = self.args.theta * self._heaviside(t - (1.0 - self.args.eta) * self.args.max_timeshift)
            pred_noise = target_pred_noise + w_t * self.nn_resize(noise_diff, (conditions.shape[0], *target_shape))
            denoised = self.noise_scheduler.denoise_step(target_noisy, target_timeshifts, pred_noise)
            if t - 1 != 0:
                s_key = self._get_keys(1)
                if self.args.same_noise:
                    n = jax.random.normal(s_key, (1, *IMAGE_SHAPE))
                    new_noise = jnp.tile(n, (conditions.shape[0], 1, 1, 1))
                else:
                    new_noise = jax.random.normal(s_key, denoised.shape)
                alpha_t = self.noise_scheduler.alphas[t, None, None, None]
                alpha_bar_t = self.noise_scheduler.alphas_bar[t, None, None, None]
                alpha_bar_n = self.noise_scheduler.alphas_bar[t - 1, None, None, None]
                noisy = _next_sample(denoised, pred_noise, alpha_t, alpha_bar_t, alpha_bar_n, new_noise)
            else:
                target_noisy = denoised
            subsamples = jnp.concatenate((subsamples, target_noisy[0].reshape(-1, *(target_noisy.shape[1:]))), axis=0)
        images = jnp.clip(target_noisy[:, :, :, 0], -1.0, 1.0)
        if save_fig:
            num_images = len(list(self.args.model.glob("samples_*.png")))
            self.logger.info(f"Save samples to '{self.args.model}/samples_{num_images}.png")
            y_size = math.ceil(math.sqrt(conditions.shape[0]))
            x_size = math.ceil(conditions.shape[0] / y_size)
            fig, axs = plt.subplots(x_size, y_size, squeeze=False, figsize=((y_size * 2) + 1, (x_size * 2) + 1))
            fig.tight_layout()
            for i, (c, ax) in enumerate(zip(conditions, axs.flat)):
                ax.matshow(images[i].reshape(IMAGE_SHAPE[:-1]), cmap="gray")
            for ax in axs.flat:
                ax.axis("off")
            fig.savefig(f"{self.args.model}/samples_{num_images}.png")
        return images, subsamples
        
    def _heaviside(self, x):
        return 0.0 if x < 0.0 else 1.0

@nnx.jit
def _next_sample(sample, pred_noise, alpha_t, alpha_bar_t, alpha_bar_n, noise):
    a = 1.0 - alpha_t
    b = 1.0 - alpha_bar_t
    mean = (1.0 / (jnp.sqrt(alpha_t) + SMALL)) * (sample - (a / jnp.sqrt(b)) * pred_noise)
    variance = (a * (1.0 - alpha_bar_n)) / b
    return mean + jnp.sqrt(variance) * noise
    
@nnx.jit(donate_argnames=("model",))
def _sample_step(model, noisy, timeshifts, conditions, bases):
    return model(noisy, timeshifts, conditions, bases)
