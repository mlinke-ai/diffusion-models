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
import shutil
import asyncio

class TrainAction(Action):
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
        loader = mnist_datasets.MNISTLoader(folder=args.data)
        self.train_images, self.train_conditions = loader.load()
        self.train_images = jnp.reshape((self.train_images - 128.0) / 128.0, (-1, *IMAGE_SHAPE))
        self.logger.info("Create model, optimizer and metrics")
        self.model = DiffusionUNet(self.rngs)
        if self.args.model.exists() and self.args.resume:
            self.logger.info(f"Restore model parameters from checkpoint '{args.model}'.")
            graphdef, state = nnx.split(self.model)
            self.ckp_opts = ocp.CheckpointManagerOptions()
            self.ckp_manager = ocp.CheckpointManager(self.args.model, options=self.ckp_opts)
            restored_state = self.ckp_manager.restore(self.ckp_manager.latest_step(), args=ocp.args.StandardRestore(state))
            self.model = nnx.merge(graphdef, restored_state)
        else:
            self.logger.info(f"Creating new model checkpoint in '{args.model}'.")
            try:
                shutil.rmtree(self.args.model)
            except FileNotFoundError as e:
                self.logger.debug(f"A model checkpoint at '{args.model}' was not found.")
            self.ckp_opts = ocp.CheckpointManagerOptions()
            self.ckp_manager = ocp.CheckpointManager(args.model, options=self.ckp_opts)
        optimizer_chain = optax.chain(optax.clip_by_global_norm(10.0), optax.adamw(learning_rate=optax.exponential_decay(init_value=args.learning_rate, transition_steps=15 * (self.train_images.shape[0] // args.batch_size), decay_rate=args.adamw_decay_rate, staircase=False)))
        self.optimizer = nnx.Optimizer(self.model, optimizer_chain, wrt=nnx.Param)
        self.metrics = nnx.MultiMetric(loss=nnx.metrics.Average("loss"))
        
    def __call__(self, epochs=None):
        self.logger.info("Train model")
        self.model.train()
        if epochs is None:
            epochs = self.args.epochs
        start_time = datetime.datetime.now()
        self.logger.info(f"Started training at {start_time}.")
        for epoch in tqdm.tqdm(range(epochs), unit="epoch", disable=self.args.verbose != 1):
            self.metrics.reset()
            s_key = self._get_keys(1)
            shuffles = jax.random.permutation(s_key, self.train_images.shape[0])
            self.train_images = self.train_images[shuffles]
            self.train_conditions = self.train_conditions[shuffles]
            for lb, ub in tqdm.tqdm(self.data_iter(), unit="batch", total=self.train_images.shape[0] // self.args.batch_size, disable=self.args.verbose != 2):
                n_key, t_key, m_key = self._get_keys(3)
                noise = jax.random.normal(n_key, (self.args.batch_size, *IMAGE_SHAPE))
                timeshifts = jax.random.uniform(t_key, self.args.batch_size, minval=0, maxval=self.args.max_timeshift).astype(jnp.int32)
                noisy = self.noise_scheduler.add_noise(self.train_images[lb:ub].copy(), timeshifts, noise)
                mode = jax.random.choice(m_key, jnp.array([True, False]), (self.args.batch_size,))
                conditions = jnp.array(self.train_conditions[lb:ub], dtype=jnp.int32)
                conditions = conditions.at[mode].set(10)
                b = nn_resize(self.train_images[lb:ub], (self.args.batch_size, 14, 14, 1))
                bases = jnp.where(jnp.expand_dims(mode, (1, 2, 3)), b, jnp.zeros_like(b))
                _train_step(self.model, self.optimizer, self.metrics, noisy, timeshifts, conditions, bases, noise)
            if self.args.verbose == 2 or (epoch + 1) % self.args.nohup == 0:
                print(f"{epoch + 1} / {epochs}", end="")
                for metric, value in self.metrics.compute().items():
                    print(f", {metric}: {value}", end="")
                delta = datetime.datetime.now() - start_time
                eta = start_time + ((delta / (epoch + 1)) * self.args.epochs)
                print(f", elabsed time: {delta}, ETA: {eta}", flush=True)
        if self.args.verbose == 0:
            print(f"Metrics after {epochs} epochs")
            for metric, value in self.metrics.compute().items():
                print(f" - {metric}: {value}")
        self.logger.info(f"Save model weights to '{self.args.model}'.")
        _, state = nnx.split(self.model)
        latest_step = x if (x := self.ckp_manager.latest_step()) is not None else 0
        self.ckp_manager.save(latest_step + self.args.epochs, args=ocp.args.StandardSave(state))
        self.ckp_manager.wait_until_finished()
        num_params = sum(x.size for x in jax.tree.leaves(state))
        disk_usage = float(asyncio.run(self.get_disk_usage(self.args.model))) / 1e6
        self.logger.info(f"Model has {num_params} parameters and uses {disk_usage:0.3f}MB on disk.")
        
    def data_iter(self):
        for i in range(0, self.train_images.shape[0], self.args.batch_size):
            j = min(i + self.args.batch_size, self.train_images.shape[0])
            yield i, j
        
    async def get_disk_usage(self, path):
        async def helper(p):
            if p.is_dir():
                return await self.get_disk_usage(p)
            else:
                stat = await asyncio.to_thread(p.stat)
                return stat.st_size
                
        futures = list()
        for p in path.iterdir():
            futures.append(helper(p))
        return sum(await asyncio.gather(*futures))

@nnx.jit(donate_argnames=("model", "optimizer"))
def _train_step(model, optimizer, metrics, noisy, timeshifts, conditions, bases, noise):
    def loss_fn(model, noisy, timeshifts, conditions, bases, noise):
        preds = model(noisy, timeshifts, conditions, bases)
        loss = optax.squared_error(predictions=preds, targets=noise).mean()
        return loss, preds
    grad_fn = nnx.value_and_grad(loss_fn, has_aux=True)
    (loss, preds), grads = grad_fn(model, noisy, timeshifts, conditions, bases, noise)
    metrics.update(loss=loss)
    optimizer.update(model, grads)
