"""Decoupled YOLOX head (yolox/models/yolo_head.py, forward only)."""
import math
from typing import Sequence

import flax.linen as nn
import jax.numpy as jnp
import numpy as np

from .layers import BaseConv, DWConv


def make_grids(img_hw, strides=(8, 16, 32)):
    """Anchor-point grids/strides for all levels, flattened row-major (h, w).

    Returns grids [A,2] (x,y cell indices) and strides [A,1] as numpy constants.
    """
    grids, strs = [], []
    for s in strides:
        h, w = img_hw[0] // s, img_hw[1] // s
        xv, yv = np.meshgrid(np.arange(w), np.arange(h))
        grids.append(np.stack([xv, yv], -1).reshape(-1, 2))
        strs.append(np.full((h * w, 1), s))
    return np.concatenate(grids).astype(np.float32), np.concatenate(strs).astype(np.float32)


class YOLOXHead(nn.Module):
    num_classes: int
    width: float = 1.0
    strides: Sequence[int] = (8, 16, 32)
    depthwise: bool = False

    @nn.compact
    def __call__(self, feats, train: bool = False):
        """Returns decoded preds [B,A,5+C] as (cx,cy,w,h,obj,cls...) in input pixels.

        Train: obj/cls are logits; also returns raw box regression [B,A,4] (for L1 loss).
        Eval: obj/cls are probabilities.
        """
        Conv = DWConv if self.depthwise else BaseConv
        hid = int(256 * self.width)
        prior = -math.log((1 - 0.01) / 0.01)
        bias_init = nn.initializers.constant(prior)

        outs = []
        for x in feats:
            x = BaseConv(hid, 1, 1)(x, train)
            c = x
            for _ in range(2):
                c = Conv(hid, 3, 1)(c, train)
            r = x
            for _ in range(2):
                r = Conv(hid, 3, 1)(r, train)
            cls = nn.Conv(self.num_classes, (1, 1), bias_init=bias_init)(c)
            reg = nn.Conv(4, (1, 1))(r)
            obj = nn.Conv(1, (1, 1), bias_init=bias_init)(r)
            o = jnp.concatenate([reg, obj, cls], -1)
            outs.append(o.reshape(o.shape[0], -1, o.shape[-1]))
        out = jnp.concatenate(outs, 1)

        img_hw = (feats[0].shape[1] * self.strides[0], feats[0].shape[2] * self.strides[0])
        grids, strs = make_grids(img_hw, self.strides)
        xy = (out[..., :2] + grids) * strs
        wh = jnp.exp(out[..., 2:4]) * strs
        rest = out[..., 4:]
        if not train:
            rest = nn.sigmoid(rest)
            return jnp.concatenate([xy, wh, rest], -1)
        return jnp.concatenate([xy, wh, rest], -1), out[..., :4]
