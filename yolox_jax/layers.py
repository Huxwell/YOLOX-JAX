"""Basic building blocks (NHWC layout), mirroring yolox/models/network_blocks.py."""
from typing import Sequence

import flax.linen as nn
import jax.numpy as jnp


def _pad(k: int):
    p = (k - 1) // 2
    return ((p, p), (p, p))


class BaseConv(nn.Module):
    """Conv2d (no bias) + BatchNorm + SiLU."""
    out_channels: int
    ksize: int
    stride: int = 1
    groups: int = 1
    act: bool = True

    @nn.compact
    def __call__(self, x, train: bool = False):
        x = nn.Conv(self.out_channels, (self.ksize, self.ksize),
                    strides=(self.stride, self.stride), padding=_pad(self.ksize),
                    feature_group_count=self.groups, use_bias=False)(x)
        # torch momentum=0.03 -> flax momentum=0.97; eps=1e-3 as in YOLOX
        x = nn.BatchNorm(use_running_average=not train, momentum=0.97, epsilon=1e-3)(x)
        return nn.silu(x) if self.act else x


class DWConv(nn.Module):
    """Depthwise 3x3 followed by pointwise 1x1."""
    out_channels: int
    ksize: int
    stride: int = 1

    @nn.compact
    def __call__(self, x, train: bool = False):
        c = x.shape[-1]
        x = BaseConv(c, self.ksize, self.stride, groups=c)(x, train)
        return BaseConv(self.out_channels, 1, 1)(x, train)


def _conv(depthwise: bool):
    return DWConv if depthwise else BaseConv


class Bottleneck(nn.Module):
    out_channels: int
    shortcut: bool = True
    expansion: float = 0.5
    depthwise: bool = False

    @nn.compact
    def __call__(self, x, train: bool = False):
        hidden = int(self.out_channels * self.expansion)
        y = BaseConv(hidden, 1, 1)(x, train)
        y = _conv(self.depthwise)(self.out_channels, 3, 1)(y, train)
        if self.shortcut and x.shape[-1] == self.out_channels:
            y = y + x
        return y


class SPPBottleneck(nn.Module):
    out_channels: int
    kernel_sizes: Sequence[int] = (5, 9, 13)

    @nn.compact
    def __call__(self, x, train: bool = False):
        x = BaseConv(x.shape[-1] // 2, 1, 1)(x, train)
        pools = [nn.max_pool(x, (k, k), strides=(1, 1), padding=((k // 2,) * 2,) * 2)
                 for k in self.kernel_sizes]
        x = jnp.concatenate([x] + pools, axis=-1)
        return BaseConv(self.out_channels, 1, 1)(x, train)


class CSPLayer(nn.Module):
    """C3 in yolov5: CSP bottleneck with 3 convolutions."""
    out_channels: int
    n: int = 1
    shortcut: bool = True
    expansion: float = 0.5
    depthwise: bool = False

    @nn.compact
    def __call__(self, x, train: bool = False):
        hidden = int(self.out_channels * self.expansion)
        x1 = BaseConv(hidden, 1, 1)(x, train)
        x2 = BaseConv(hidden, 1, 1)(x, train)
        for _ in range(self.n):
            x1 = Bottleneck(hidden, self.shortcut, 1.0, self.depthwise)(x1, train)
        return BaseConv(self.out_channels, 1, 1)(jnp.concatenate([x1, x2], -1), train)


class Focus(nn.Module):
    """Space-to-depth stem: (B,H,W,C) -> (B,H/2,W/2,4C) then conv."""
    out_channels: int
    ksize: int = 1
    stride: int = 1

    @nn.compact
    def __call__(self, x, train: bool = False):
        # same channel order as torch: (tl, bl, tr, br)
        x = jnp.concatenate([x[:, ::2, ::2], x[:, 1::2, ::2],
                             x[:, ::2, 1::2], x[:, 1::2, 1::2]], axis=-1)
        return BaseConv(self.out_channels, self.ksize, self.stride)(x, train)
