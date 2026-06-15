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
import mnist_datasets
import math
import matplotlib.pyplot as plt

jax.config.update("jax_debug_nans", True)
jax.config.update("jax_debug_infs", True)

class TestAction(Action):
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
        self.key = jax.random.key(int(datetime.datetime.now().timestamp()) if self.args.seed == -1 else self.args.seed)
        self.rngs = nnx.Rngs(self.key)
        loader = mnist_datasets.MNISTLoader(folder=self.args.data)
        self.test_images, self.test_conditions = loader.load(train=False)
        self.test_images = jnp.reshape((self.test_images - 128.0) / 128.0, (-1, *IMAGE_SHAPE))
        self.logger.info(f"Restore model parameters from checkpoint '{self.args.model}'.")
        self.model = DiffusionUNet(self.rngs)
        if self.args.model.exists():
            graphdef, state = nnx.split(self.model)
            self.ckp_opts = ocp.CheckpointManagerOptions()
            self.ckp_manager = ocp.CheckpointManager(self.args.model, options=self.ckp_opts)
            restored_state = self.ckp_manager.restore(self.ckp_manager.latest_step(), args=ocp.args.StandardRestore(state))
            self.model = nnx.merge(graphdef, restored_state)
            num_params = sum(x.size for x in jax.tree.leaves(restored_state))
            self.logger.info(f"Successfully restored {num_params} paramters from model checkpoint.")
        else:
            self.logger.error(f"Model checkpoint at '{self.args.model}' does not exist.")
            raise NameError(f"Model checkpoint at '{self.args.model}' does not exist.")
        self.metrics = nnx.MultiMetric(mse=nnx.metrics.Average("mse"), kl_divergence=nnx.metrics.Average("kl_divergence"))

    def __call__(self, save_fig=True):
        self.logger.info("Test model")
        self.model.eval()
        start_time = datetime.datetime.now()
        self.logger.info(f"Startet testing at {start_time}.")
        self.metrics.reset()
        s_key = self._get_keys(1)
        shuffles = jax.random.permutation(s_key, self.test_images.shape[0])
        self.test_images = self.test_images[shuffles]
        self.test_conditions = self.test_conditions[shuffles]
        for lb, ub in tqdm.tqdm(self.data_iter(), unit="batch", total=math.ceil(self.test_images.shape[0] / self.args.batch_size), disable=self.args.verbose != 2):
            n_key, t_key, m_key = self._get_keys(3)
            noise = jax.random.normal(n_key, (ub - lb, *IMAGE_SHAPE))
            timeshifts = jax.random.uniform(t_key, ub - lb, minval=0, maxval=self.args.max_timeshift).astype(jnp.int32)
            noisy = self.noise_scheduler.add_noise(self.test_images[lb:ub].copy(), timeshifts, noise)
            mode = jax.random.choice(m_key, jnp.array([True, False]), (ub - lb,))
            conditions = jnp.array(self.test_conditions[lb:ub], dtype=jnp.int32)
            conditions = conditions.at[mode].set(10)
            b = resize(self.test_images[lb:ub].copy(), (ub - lb, 14, 14, 1))
            bases = jnp.where(jnp.expand_dims(mode, (1, 2, 3)), b, jnp.zeros_like(b))
            _test_step(self.model, self.metrics, noisy, timeshifts, conditions, bases, noise)
        print("Test metrics")
        for metric, value in self.metrics.compute().items():
            print(f" - {metric}: {value}")
        # generate test image
        conditions = jnp.kron(jnp.ones(10, dtype=jnp.int32), jnp.arange(10, dtype=jnp.int32))
        n_key = self._get_keys(1)
        n = jax.random.normal(n_key, (10, *IMAGE_SHAPE))
        noisy = jnp.tile(n, (10, 1, 1, 1))
        bases = jnp.zeros_like(noisy)
        for t in tqdm.tqdm(range(self.args.max_timeshift, 0, -1), unit="step", disable=self.args.verbose != 2):
            timeshifts = jnp.full(conditions.shape[0], t, dtype=jnp.int32)
            pred_noise = _sample_step(self.model, noisy, timeshifts, conditions, bases)
            denoised = self.noise_scheduler.denoise_step(noisy, timeshifts, pred_noise)
            #if not jnp.any(jnp.isnan(denoised)):
            #    print(f"{denoised.min()=} {denoised.mean()=} {denoised.std()=} {denoised.max()=}")
            if t - 1 != 0:
                s_key = self._get_keys(1)
                new_noise = jax.random.normal(s_key, noisy.shape)
                gamma_t = self.noise_scheduler.gamma(timeshifts)
                gamma_bar_t = self.noise_scheduler.gamma_bar(timeshifts)
                gamma_bar_n = self.noise_scheduler.gamma_bar(timeshifts - 1)
                noisy = _next_sample(nnx.tanh(denoised), pred_noise, gamma_t, gamma_bar_t, gamma_bar_n, new_noise)
            else:
                noisy = denoised
            #if not jnp.any(jnp.isnan(noisy)):
            #    print(f"{noisy.min()=} {noisy.mean()=} {noisy.std()=} {noisy.max()=}")
        print(f"{noisy.min()=} {noisy.mean()=} {noisy.std()=} {noisy.max()=}")
        images = jnp.clip(noisy[:, :, :, 0], -1.0, 1.0)
        if save_fig:
            num_images = len(list(self.args.model.parent.glob("samples_*.png")))
            self.logger.info(f"Save samples to '{self.args.model.parent}/samples_{num_images}.png'")
            y_size = math.ceil(math.sqrt(conditions.shape[0]))
            x_size = math.ceil(conditions.shape[0] / y_size)
            fig, axs = plt.subplots(x_size, y_size, squeeze=False, figsize=((y_size * 2) + 1, (x_size * 2) + 1))
            for i, (c, ax) in enumerate(zip(conditions, axs.flat)):
                ax.matshow(images[i].reshape(IMAGE_SHAPE[:-1]), cmap="gray")
            for ax in axs.flat:
                ax.axis("off")
            fig.savefig(f"{self.args.model.parent}/samples_{num_images}.png")
        return images, None

    def data_iter(self):
        for i in range(0, self.test_images.shape[0], self.args.batch_size):
            j = min(i + self.args.batch_size, self.test_images.shape[0])
            yield i, j

def _test_step(model, metrics, noisy, timeshifts, conditions, bases, noise):
    preds = _sample_step(model, noisy, timeshifts, conditions, bases)
    mse = optax.squared_error(predictions=preds, targets=noise).mean()
    mu_preds = preds.mean()
    sigma_preds = preds.std()
    kl_divergence = jnp.log(sigma_preds / 1.0) + (1.0 + mu_preds ** 2) / (2 * sigma_preds ** 2) - 0.5
    metrics.update(mse=mse, kl_divergence=kl_divergence)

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
