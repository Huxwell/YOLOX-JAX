"""CSPDarknet backbone and PAFPN neck (yolox/models/darknet.py, yolo_pafpn.py)."""
import flax.linen as nn
import jax.numpy as jnp

from .layers import BaseConv, CSPLayer, DWConv, Focus, SPPBottleneck


def upsample2x(x):
    return jnp.repeat(jnp.repeat(x, 2, axis=1), 2, axis=2)  # nearest


class CSPDarknet(nn.Module):
    dep_mul: float = 1.0
    wid_mul: float = 1.0
    depthwise: bool = False

    @nn.compact
    def __call__(self, x, train: bool = False):
        Conv = DWConv if self.depthwise else BaseConv
        base = int(self.wid_mul * 64)
        depth = max(round(self.dep_mul * 3), 1)

        x = Focus(base, ksize=3)(x, train)
        x = Conv(base * 2, 3, 2)(x, train)
        x = CSPLayer(base * 2, depth, depthwise=self.depthwise)(x, train)
        x = Conv(base * 4, 3, 2)(x, train)
        x = CSPLayer(base * 4, depth * 3, depthwise=self.depthwise)(x, train)
        d3 = x
        x = Conv(base * 8, 3, 2)(x, train)
        x = CSPLayer(base * 8, depth * 3, depthwise=self.depthwise)(x, train)
        d4 = x
        x = Conv(base * 16, 3, 2)(x, train)
        x = SPPBottleneck(base * 16)(x, train)
        x = CSPLayer(base * 16, depth, shortcut=False, depthwise=self.depthwise)(x, train)
        return d3, d4, x


class YOLOPAFPN(nn.Module):
    depth: float = 1.0
    width: float = 1.0
    depthwise: bool = False

    @nn.compact
    def __call__(self, x, train: bool = False):
        w, n, dw = self.width, round(3 * self.depth), self.depthwise
        Conv = DWConv if dw else BaseConv
        x2, x1, x0 = CSPDarknet(self.depth, self.width, dw)(x, train)

        fpn0 = BaseConv(int(512 * w), 1, 1)(x0, train)
        f = jnp.concatenate([upsample2x(fpn0), x1], -1)
        f = CSPLayer(int(512 * w), n, False, depthwise=dw)(f, train)

        fpn1 = BaseConv(int(256 * w), 1, 1)(f, train)
        f = jnp.concatenate([upsample2x(fpn1), x2], -1)
        pan2 = CSPLayer(int(256 * w), n, False, depthwise=dw)(f, train)

        p = Conv(int(256 * w), 3, 2)(pan2, train)
        pan1 = CSPLayer(int(512 * w), n, False, depthwise=dw)(jnp.concatenate([p, fpn1], -1), train)

        p = Conv(int(512 * w), 3, 2)(pan1, train)
        pan0 = CSPLayer(int(1024 * w), n, False, depthwise=dw)(jnp.concatenate([p, fpn0], -1), train)
        return pan2, pan1, pan0
