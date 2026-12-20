import flax.linen as nn

from .backbone import YOLOPAFPN
from .head import YOLOXHead

# name -> (depth, width, depthwise)
CONFIGS = {
    "yolox-nano": (0.33, 0.25, True),
    "yolox-tiny": (0.33, 0.375, False),
    "yolox-s": (0.33, 0.50, False),
    "yolox-m": (0.67, 0.75, False),
    "yolox-l": (1.0, 1.0, False),
    "yolox-x": (1.33, 1.25, False),
}


class YOLOX(nn.Module):
    num_classes: int = 80
    depth: float = 1.0
    width: float = 1.0
    depthwise: bool = False

    @nn.compact
    def __call__(self, x, train: bool = False):
        """x: [B,H,W,3] float32 (0-255 BGR like upstream, no normalization), H,W divisible by 32."""
        feats = YOLOPAFPN(self.depth, self.width, self.depthwise)(x, train)
        return YOLOXHead(self.num_classes, self.width, depthwise=self.depthwise)(feats, train)


def build_yolox(name: str = "yolox-s", num_classes: int = 80) -> YOLOX:
    d, w, dw = CONFIGS[name]
    return YOLOX(num_classes, d, w, dw)
