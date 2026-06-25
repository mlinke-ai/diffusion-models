from .action import Action
from ..schedulers import *
from ..utils import *
from ..model import DiffusionUNet
from flax import nnx
import orbax.checkpoint as ocp
import optax
import datetime
import tqdm
import jax
import jax.numpy as jnp
import math
import matplotlib.pyplot as plt

class InpaintAction(Action):
    def __init__(self, args, logger):
        self.args = args
        self.args.model = self.args.model / "state"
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
            self.ckp_manager = ocp.CheckpointManager(self.args.model, options=self.ckp_opts)
            restored_state = self.ckp_manager.restore(self.ckp_manager.latest_step(), args=ocp.args.StandardRestore(state))
            self.model = nnx.merge(graphdef, restored_state)
            num_params = sum(x.size for x in jax.tree.leaves(restored_state))
            self.logger.info(f"Successfully restored {num_params} from model checkpoint.")
        else:
            self.logger.error(f"Model checkpoint at '{self.args.model}' does not exist.")
            raise NameError(f"Model checkpoint at '{self.args.model}' does not exist.")
    
    def __call__(self, conditions=None, bases=None, masks=None, noise=None, save_fig=True):
        self.logger.info("Inpaint from model")
        self.model.eval()
        if conditions is None:
            conditions = jnp.array(self.args.conditions)
        if noise is None:
            n_key = self._get_keys(1)
            if self.args.same_noise:
                n = jax.random.normal(n_key, (1, *IMAGE_SHAPE))
                noisy = jnp.tile(n, (conditions.shape[0], 1, 1, 1))
            else:
                noisy = jax.random.normal(n_key, (conditions.shape[0], *IMAGE_SHAPE))
        else:
            assert noise.shape[1:] == IMAGE_SHAPE, "Shape of noise does not match image shape!"
            assert noise.shape[0] == conditions.shape[0], "Number of noisy images does not match number of conditions!"
            noisy = noise.copy()
        if masks is None:
            pass
        subsamples = noisy[0].copy().reshape(-1, *IMAGE_SHAPE)
        for t in tqdm.tqdm(range(self.args.max_timeshift, 0, -1), unit="step", disable=self.args.verbose != 2):
            timeshifts = jnp.full(conditions.shape[0], t, dtype=jnp.int32)
            pred_noise = _sample_step(self.model, noisy, timeshifts, conditions, jnp.zeros_like(noisy))
            denoised = self.noise_scheduler.denoise_step(noisy, timeshifts, pred_noise)
            if t - 1 != 0:
                s_key = self._get_keys()
                if self.args.same_noise:
                    n = jax.random.normal(s_key, (1, *IMAGE_SHAPE))
                    new_noise = jnp.tile(n, (conditions.shape[0], 1, 1, 1))
                else:
                    new_noise = jax.random.normal(s_key, denoised.shape)
                gamma_t = self.noise_scheduler.gamma(timeshifts)
                gamma_bar_t = self.noise_scheduler.gamma_bar(timeshifts)
                gamma_bar_n = self.noise_scheduler.gamma_bar(timeshifts - 1)
                noisy = _next_sample(nnx.tanh(denoised), pred_noise, gamma_t, gamma_bar_t, gamma_bar_n, new_noise)
            else:
                noisy = denoised
            b_key = self._get_keys()
            if self.args.same_noise:
                b = jax.random.normal(b_key, (1, *IMAGE_SAHPE))
                base_noise = jnp.tile(b, (conditions.shape[0], 1, 1, 1))
            else:
                base_noise = jax.random.normal(b_key, bases.shape)
            noisy_bases = self.noise_scheduler.add_noise(bases.copy(), timeshifts - 1, base_noise)
            noisy_bases = (noisy_bases - noisy_bases.min()) / (noisy_bases.max() - noisy_bases.min())
            noisy_bases = noisy_bases * (noisy.max() - noisy.min()) + noisy.min()
            noisy = masks * noisy_bases + (1.0 - masks) * noisy
            subsamples = jnp.concatenate((subsamples, noisy[0].reshape(-1, *IMAGE_SHAPE)), axis=0)
        images = jnp.clip(noisy[:, :, :, 0], -1.0, 1.0)
        if save_fig:
            num_images = len(list(self.args.model.parent.glob("samples_*.png")))
            self.logger.info(f"Save samples to '{self.args.model.parent}/samples_{num_images}.png")
            y_size = math.ceil(math.sqrt(conditions.shape[0]))
            x_size = math.ceil(conditions.shape[0] / y_size)
            fig, axs = plt.subplots(x_size, y_size, squeeze=False, figsize=((y_size * 2) + 1, (x_size * 2) + 1))
            fig.tight_layout()
            for i, (c, ax) in enumerate(zip(conditions, axs.flat)):
                ax.mathshow(images[i].reshape(IMAGE_SHAPE[:-1]), cmap="gray")
            for ax in axs.flat:
                ax.axis("off")
            fig.savefig(f"{self.args.model.parent}/samples_{num_images}.png")
        return images, subsamples
        
@nnx.jit
def _next_sample(sample, pred_noise, gamma_t, gamma_bar_t, gamma_bar_n, noise):
    a = 1.0 - gamma_t
    b = 1.0 - gamma_bar_t
    mean = (1.0 / (jnp.sqrt(gamma_t) + SMALL)) * (sample - (a / jnp.sqrt(b)) * pred_noise)
    variance = (a * (1.0 - gamma_bar_n)) / b
    return mean + jnp.sqrt(variance) * noise

@nnx.jit(donate_argnames=("model",))
def _sample_step(model, noisy, timeshifts, conditions, bases):
    return model(noisy, timeshifts, conditions, bases)
