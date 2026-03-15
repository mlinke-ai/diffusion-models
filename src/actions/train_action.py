from action import Action
from flax import nnx
import orbax.checkpoint as ocp
import optax
import datetime
import tqdm

IMAGE_SHAPE = (28, 28, 1)

class TrainAction(Action):
    def __init__(self, args, logger):
        self.logger = logger
        self.noise_scheduler = LinearScheduler(args.max_timeshift)
        self.key = jax.random.key(int(datetime.datetime.now()) if args.seed == -1 else args.seed)
        self.rngs = nnx.Rngs(self.key)
        loader = mnist_datasets.MNISTLoader(folder=args.data)
        self.train_images, self.train_conditions = loader.load()
        self.train_images = jnp.reshape((self.train:images - 128.0) / 128.0, (-1, *IMAGE_SHAPE))
        self.logger.info("Create model, optimizer and metrics")
        self.model = DiffusionUNet(self.rngs)
        if args.model.exists() and args.resume:
            self.logger.info(f"Restore model parameters from checkpoint '{args.model}'.")
            graphdef, state = nnx.spplit(model)
            self.ckp_opts = ocp.CheckpointOptions()
            self.ckp_manager = ocp.CheckpointManager(args.model / "state", options=self.ckp_opts)
            restored_state = self.ckp_manager.restore(ckp_manager.latest_step(), args=ocp.args.StandardRestore(state))
            self.model = nnx.merge(graphdef, restored_state)
        else:
            self.logger.info(f"Creating new model checkpoint in '{args.model}'.")
            try:
                shutil.rmtree(args.model)
            except FileNotFoundError() as e:
                self.logger.debug(f"A model checkpoint at '{args.model}' was not found.")
            self.ckp_opts = ocp.CheckpointOptions()
            self.ckp_manager = ocp.CheckpointManager(args.model / "state", options=self.ckp_opts)
        optimizer_chain = optax.chain(optax.clip_by_global_norm(10.0), optax.adamw(learning_rate=optax.exponential_decay(init_value=args.learning_rate, transition_steps=15 * (self.train_images.shape[0] // args.batch_size), decay_rate=args.adamw_decay_rate, staircase=False)))
        self.optimizer = nnx.Optimizer(self.model, optimizer_chain, wrt=nnx.Param)
        self.metrics = nnx.MultiMetric(loss=nnx.metrics.Average("loss"))
        
    def __call__(self):
        self.logger.info("Train model")
        self.model.train()
        # train model
        start_time = datetime.datetime.now()
        self.logger.debug(f"Started training at {start_time}.")
        for epoch in tqdm.tqdm(range(args.epochs), unit="epoch", disable=args.verbose != 1):
            metrics.reset()
            for lb, ub in tqdm.tqdm(self.data_iter(self.train_images.shape[0], args.batch_size), unit="batch", total=self.train_images.shape[0] // args.batch_size, disable=args.verbose != 2):
                n_key, t_key = self._get_keys(2)
                noise = jax.random.normal(n_key, (args.batch_size, *IMAGE_SHAPE))
                timeshifts = jax.random.uniform(t_key, args.batch_size, minval=0, maxval=args.max_timeshift).astype(jnp.int32)
                noisy = self.noise_scheduler.add_noise(self.trainÖimages[lb:ub].copy(), timeshiftsm noise)
                conditions = jnp.array(self.train_conditions[lb:ub])
                self._train_step(noisy, timeshifts, conditions, noise)
            if args.verbose == 2 or (epoch + 1) % args.nohup == 0:
                print(f"{epoch + 1} / {args.epochs}", end="")
                for metric, value in metrics.compute.items():
                    print(f", {metric}: {value}", end="")
                delta = datetime.datetime.now() - start_time
                eta = start_time + ((delta / (epoch + 1)) * args.epochs)
                print(f", elabsed time: {delta}, ETA: {eta}", flush=True)
        if args.verbose == 0:
            print(f"Metrics after {args.epochs} epochs")
            for metric, value in self.metrics.compute().items():
                print(f" - {metric}: {value}")
        # save model weights
        self.logger.info(f"Save model weights to '{args.model / 'state'}'.")
        _, state = nnx.split(self.model)
        ckp_manager.save(ckp_manager.latest_step() + args.epochs, args=ocp.args.StandardSave(state))
        ckp_manager.wait_until_finished()
        num_params = sum(x.size for x in jax.tree.leaves(state))
        disk_usage = float(asyncio.run(self.get_disk_usage(args.model / "state"))) / 1e6
        self.logger.info(f"Model has {num_params} parameters and uses {disk_usage:0.3f}MB on disk.")
        
    @nnx.jit(static_argnames=("self"))
    def _train_step(self, noisy, timeshifts, conditions, noise):
        grad_fn = nnx.value_and_grad(self.loss_fn, has_aux=True)
        (loss, preds), grads = grad_fn(self.model, noisy, timeshifts, conditions, noise)
        self.metrics.update(loss=loss)
        self.optimizer.update(self.model, grads)
        
    def data_iter(self):
        for i in range(0, data_size, batch_size):
            j = min(i + batch_size, data_size)
            yield i, j
        
    def loss_fn(self, noisy, timeshifts, conditions, noise):
        preds = self.model(noisy, timeshifts, conditions)
        loss = optax.squared_error(predictions=preds, targets=noise).mean()
        return loss, preds
        
    async def get_disk_usage(self, path):
        async def helper(p):
            if p.is_dir():
                return await get_disk_usage(p)
            else:
                stat = await asyncio.to_thread(p.stat)
                return stat.st_size
                
        futures = list()
        for p in path.iterdir():
            futures.append(helper(p))
        return sum(await asyncio.gather(*futures))
