"""Train state, optimizer and jitted train step."""
from typing import Any

import flax
import jax
import jax.numpy as jnp
import optax
from flax.training import train_state

from .loss import yolox_loss


class TrainState(train_state.TrainState):
    batch_stats: Any
    ema_params: Any
    ema_stats: Any
    ema_updates: int = 0


def cosine_warmup_schedule(base_lr, total_steps, warmup_steps, min_lr_ratio=0.05):
    """Quadratic warmup then cosine decay (YOLOX 'yoloxwarmcos')."""
    min_lr = base_lr * min_lr_ratio

    def sched(step):
        step = jnp.asarray(step, jnp.float32)
        warm = base_lr * (step / max(warmup_steps, 1)) ** 2
        t = jnp.clip((step - warmup_steps) / max(total_steps - warmup_steps, 1), 0, 1)
        cos = min_lr + 0.5 * (base_lr - min_lr) * (1 + jnp.cos(jnp.pi * t))
        return jnp.where(step < warmup_steps, warm, cos)
    return sched


def make_optimizer(lr_schedule, momentum=0.9, weight_decay=5e-4):
    # decay only conv/linear kernels (ndim > 1), as upstream skips BN and biases
    mask = lambda params: jax.tree.map(lambda p: p.ndim > 1, params)
    return optax.chain(
        optax.add_decayed_weights(weight_decay, mask),
        optax.sgd(lr_schedule, momentum=momentum, nesterov=True),
    )


def create_state(model, rng, input_hw, tx):
    v = model.init(rng, jnp.zeros((1, *input_hw, 3)))
    return TrainState.create(apply_fn=model.apply, params=v["params"], tx=tx,
                             batch_stats=v["batch_stats"], ema_params=v["params"],
                             ema_stats=v["batch_stats"])


def make_train_step(num_classes, input_hw, use_l1=False, ema_decay=0.9998):
    @jax.jit
    def step(state, images, gt, valid):
        def loss_fn(params):
            (preds, raw), upd = state.apply_fn(
                {"params": params, "batch_stats": state.batch_stats}, images,
                train=True, mutable=["batch_stats"])
            total, aux = yolox_loss(preds, raw, gt, valid, num_classes, input_hw, use_l1)
            return total, (aux, upd["batch_stats"])

        (_, (aux, stats)), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params)
        n = state.ema_updates + 1
        d = ema_decay * (1 - jnp.exp(-n / 2000.0))
        ema = lambda e, p: jax.tree.map(lambda a, b: d * a + (1 - d) * b, e, p)
        new = state.apply_gradients(grads=grads, batch_stats=stats)
        new = new.replace(ema_params=ema(state.ema_params, new.params),
                          ema_stats=ema(state.ema_stats, stats), ema_updates=n)
        return new, aux
    return step
