import jax
import jax.numpy as jnp
import numpy as np
import optax

from yolox_jax import build_yolox
from yolox_jax.loss import yolox_loss
from yolox_jax.postprocess import nms, postprocess
from yolox_jax.train import create_state, make_optimizer, make_train_step

HW = (64, 64)


def _batch():
    rng = np.random.RandomState(0)
    img = rng.rand(2, *HW, 3).astype(np.float32) * 255
    gt = np.zeros((2, 4, 5), np.float32)
    gt[0, 0] = [1, 32, 32, 24, 20]
    gt[0, 1] = [0, 12, 40, 16, 16]
    gt[1, 0] = [2, 30, 30, 40, 40]
    valid = np.zeros((2, 4), bool)
    valid[0, :2] = valid[1, 0] = True
    return img, gt, valid


def test_shapes_and_eval_probs():
    m = build_yolox("yolox-nano", 3)
    x = jnp.zeros((1, *HW, 3))
    v = m.init(jax.random.PRNGKey(0), x)
    out = m.apply(v, x)
    assert out.shape == (1, 8 * 8 + 4 * 4 + 2 * 2, 8)
    assert float(out[..., 4:].min()) >= 0 and float(out[..., 4:].max()) <= 1


def test_param_counts_match_upstream():
    for name, ref in [("yolox-nano", 0.91), ("yolox-s", 8.97)]:
        m = build_yolox(name, 80)
        v = m.init(jax.random.PRNGKey(0), jnp.zeros((1, 64, 64, 3)))
        n = sum(p.size for p in jax.tree.leaves(v["params"])) / 1e6
        assert abs(n - ref) < 0.01, (name, n)


def test_loss_finite_and_assigns():
    m = build_yolox("yolox-nano", 3)
    img, gt, valid = _batch()
    v = m.init(jax.random.PRNGKey(0), jnp.asarray(img))
    preds, raw = m.apply(v, jnp.asarray(img), train=True, mutable=["batch_stats"])[0]
    total, aux = yolox_loss(preds, raw, jnp.asarray(gt), jnp.asarray(valid), 3, HW, use_l1=True)
    assert np.isfinite(float(total))
    assert float(aux["num_fg"]) >= 3  # at least one anchor per gt


def test_no_gt_image():
    m = build_yolox("yolox-nano", 3)
    img, gt, valid = _batch()
    valid[:] = False
    v = m.init(jax.random.PRNGKey(0), jnp.asarray(img))
    preds, raw = m.apply(v, jnp.asarray(img), train=True, mutable=["batch_stats"])[0]
    total, _ = yolox_loss(preds, raw, jnp.asarray(gt), jnp.asarray(valid), 3, HW)
    assert np.isfinite(float(total))


def test_overfit_one_batch():
    m = build_yolox("yolox-nano", 3)
    img, gt, valid = _batch()
    tx = make_optimizer(optax.constant_schedule(0.01))
    state = create_state(m, jax.random.PRNGKey(0), HW, tx)
    step = make_train_step(3, HW)
    args = (jnp.asarray(img), jnp.asarray(gt), jnp.asarray(valid))
    state, first = step(state, *args)
    for _ in range(40):
        state, aux = step(state, *args)
    assert float(aux["loss"]) < 0.7 * float(first["loss"])
    assert np.isfinite(float(aux["loss"]))


def test_nms():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [20, 20, 30, 30]], np.float32)
    keep = nms(boxes, np.array([0.9, 0.8, 0.7]), 0.45)
    assert list(keep) == [0, 2]
    p = np.zeros((1, 3, 7), np.float32)
    p[0, :, :4] = [[5, 5, 10, 10], [5.5, 5.5, 10, 10], [25, 25, 10, 10]]
    p[0, :, 4] = 1
    p[0, :, 5] = [0.9, 0.8, 0.7]
    det = postprocess(p, 0.5, 0.45)[0]
    assert det.shape == (2, 7)
