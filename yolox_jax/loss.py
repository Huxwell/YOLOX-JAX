"""YOLOX loss with SimOTA assignment, in static-shape JAX.

Targets are padded: gt [B,G,5] = (class, cx, cy, w, h) in input pixels, valid [B,G] bool.
"""
import jax
import jax.numpy as jnp
import optax

from .head import make_grids


def pairwise_iou(a, b):
    """a [N,4], b [M,4] in (cx,cy,w,h) -> [N,M]."""
    a_tl, a_br = a[:, None, :2] - a[:, None, 2:] / 2, a[:, None, :2] + a[:, None, 2:] / 2
    b_tl, b_br = b[None, :, :2] - b[None, :, 2:] / 2, b[None, :, :2] + b[None, :, 2:] / 2
    tl, br = jnp.maximum(a_tl, b_tl), jnp.minimum(a_br, b_br)
    inter = jnp.prod(jnp.clip(br - tl, 0), -1)
    area_a, area_b = jnp.prod(a[:, 2:], -1)[:, None], jnp.prod(b[:, 2:], -1)[None]
    return inter / (area_a + area_b - inter + 1e-16)


def elementwise_iou(a, b):
    """a, b [...,4] in (cx,cy,w,h) -> [...]."""
    tl = jnp.maximum(a[..., :2] - a[..., 2:] / 2, b[..., :2] - b[..., 2:] / 2)
    br = jnp.minimum(a[..., :2] + a[..., 2:] / 2, b[..., :2] + b[..., 2:] / 2)
    inter = jnp.prod(jnp.clip(br - tl, 0), -1)
    return inter / (jnp.prod(a[..., 2:], -1) + jnp.prod(b[..., 2:], -1) - inter + 1e-16)


def simota(pred, gt, valid, grids, strides, num_classes, center_radius=2.5, topk=10):
    """One image. pred [A,5+C] (decoded, logits), gt [G,5]. Returns (fg [A], gt_idx [A], iou [A])."""
    A, G = pred.shape[0], gt.shape[0]
    gt_cls, gt_box = gt[:, 0].astype(jnp.int32), gt[:, 1:5]
    xc = (grids[:, 0:1] + 0.5) * strides      # [A,1]
    yc = (grids[:, 1:2] + 0.5) * strides
    xc, yc = xc[:, 0][None], yc[:, 0][None]   # [1,A]
    s = strides[:, 0][None]

    def inside(l, t, r, b):
        return (xc - l > 0) & (yc - t > 0) & (r - xc > 0) & (b - yc > 0)

    cx, cy, w, h = [gt_box[:, i:i + 1] for i in range(4)]
    in_box = inside(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2) & valid[:, None]
    in_ctr = inside(cx - center_radius * s, cy - center_radius * s,
                    cx + center_radius * s, cy + center_radius * s) & valid[:, None]
    cand = in_box.any(0) | in_ctr.any(0)                     # [A]
    both = in_box & in_ctr                                   # [G,A]

    ious = pairwise_iou(gt_box, pred[:, :4])                 # [G,A]
    iou_cost = -jnp.log(ious + 1e-8)
    p = jnp.sqrt(jax.nn.sigmoid(pred[:, 5:]) * jax.nn.sigmoid(pred[:, 4:5]))  # [A,C]
    onehot = jax.nn.one_hot(gt_cls, num_classes)             # [G,C]
    pc = jnp.clip(p, 1e-12, 1 - 1e-7)                        # torch BCE clamps log at -100
    cls_cost = -(onehot[:, None] * jnp.log(pc)[None]
                 + (1 - onehot[:, None]) * jnp.log1p(-pc)[None]).sum(-1)       # [G,A]
    cost = cls_cost + 3.0 * iou_cost + 1e5 * (~both)
    big = 1e9
    cost = jnp.where(cand[None] & valid[:, None], cost, big)

    # dynamic k from top-k IoUs among candidates
    ious_c = jnp.where(cand[None], ious, 0.0)
    k = min(topk, A)
    dyn_k = jnp.maximum(jnp.floor(jax.lax.top_k(ious_c, k)[0].sum(1)).astype(jnp.int32), 1)
    _, idx = jax.lax.top_k(-cost, k)                         # [G,k] lowest-cost anchors
    keep = (jnp.arange(k)[None] < dyn_k[:, None]) & valid[:, None] & cand[idx]
    match = jnp.zeros((G, A), bool).at[jnp.arange(G)[:, None], idx].max(keep)

    # anchors claimed by several gts keep only the cheapest one
    multi = match.sum(0) > 1
    best = jnp.argmin(cost, 0)
    match = jnp.where(multi[None], jax.nn.one_hot(best, G, axis=0, dtype=bool), match)
    fg = match.any(0)
    gt_idx = jnp.argmax(match, 0)
    iou = jnp.where(match, ious, 0).sum(0)
    return jax.lax.stop_gradient((fg, gt_idx, iou))


def yolox_loss(preds, raw_reg, gt, valid, num_classes, img_hw, use_l1=False):
    """preds [B,A,5+C], raw_reg [B,A,4]; returns total loss and dict of parts."""
    grids, strides = make_grids(img_hw)
    grids, strides = jnp.asarray(grids), jnp.asarray(strides)
    fg, gidx, piou = jax.vmap(
        lambda p, g, v: simota(p, g, v, grids, strides, num_classes))(
        jax.lax.stop_gradient(preds), gt, valid)             # [B,A]

    tbox = jnp.take_along_axis(gt[..., 1:5], gidx[..., None], 1)     # [B,A,4]
    tcls = jnp.take_along_axis(gt[..., 0], gidx, 1).astype(jnp.int32)
    fgf = fg.astype(jnp.float32)
    n_fg = jnp.maximum(fgf.sum(), 1.0)

    iou = elementwise_iou(preds[..., :4], tbox)
    loss_iou = ((1 - iou ** 2) * fgf).sum() / n_fg
    loss_obj = (optax.sigmoid_binary_cross_entropy(preds[..., 4], fgf)).sum() / n_fg
    cls_t = jax.nn.one_hot(tcls, num_classes) * piou[..., None]
    loss_cls = (optax.sigmoid_binary_cross_entropy(preds[..., 5:], cls_t).sum(-1) * fgf).sum() / n_fg
    loss_l1 = jnp.zeros(())
    if use_l1:
        l1_t = jnp.concatenate([tbox[..., :2] / strides - grids,
                                jnp.log(tbox[..., 2:] / strides + 1e-8)], -1)
        loss_l1 = (jnp.abs(raw_reg - l1_t).sum(-1) * fgf).sum() / n_fg
    total = 5.0 * loss_iou + loss_obj + loss_cls + loss_l1
    return total, dict(loss=total, iou=loss_iou, obj=loss_obj, cls=loss_cls, l1=loss_l1, num_fg=n_fg)
