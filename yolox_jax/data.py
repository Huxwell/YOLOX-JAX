"""COCO dataset, augmentations (letterbox, flip, colour jitter, mosaic) and a batching loader.

Images are returned as BGR float32 in [0,255] with no normalisation, matching upstream YOLOX
(so converted upstream weights see the same input convention).
"""
import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

PAD_VALUE = 114


class CocoDataset:
    def __init__(self, img_dir, ann_file):
        with open(ann_file) as f:
            d = json.load(f)
        self.img_dir = img_dir
        self.cat_ids = sorted(c["id"] for c in d["categories"])
        self.cat_to_idx = {c: i for i, c in enumerate(self.cat_ids)}
        self.num_classes = len(self.cat_ids)
        per_img = {im["id"]: [] for im in d["images"]}
        for a in d["annotations"]:
            x, y, w, h = a["bbox"]
            if a.get("iscrowd", 0) or w < 1 or h < 1 or a["image_id"] not in per_img:
                continue
            per_img[a["image_id"]].append([x, y, x + w, y + h, self.cat_to_idx[a["category_id"]]])
        self.items = [(im["id"], im["file_name"], np.asarray(per_img[im["id"]], np.float32).reshape(-1, 5))
                      for im in d["images"]]

    def __len__(self):
        return len(self.items)

    def load(self, i):
        """-> (RGB uint8 HxWx3, boxes xyxy [N,4], cls [N])"""
        _, fn, ann = self.items[i]
        img = np.asarray(Image.open(os.path.join(self.img_dir, fn)).convert("RGB"))
        return img, ann[:, :4].copy(), ann[:, 4].copy()


def letterbox(img, boxes, size):
    """Resize keeping aspect ratio into top-left of a size=(H,W) canvas padded with 114."""
    h, w = img.shape[:2]
    r = min(size[0] / h, size[1] / w)
    nh, nw = max(int(h * r), 1), max(int(w * r), 1)
    resized = np.asarray(Image.fromarray(img).resize((nw, nh), Image.BILINEAR))
    out = np.full((size[0], size[1], 3), PAD_VALUE, np.uint8)
    out[:nh, :nw] = resized
    return out, boxes * r, r


def _clip_filter(boxes, cls, h, w, orig_boxes=None, min_side=2, min_keep=0.2):
    """Clip boxes to the image and drop ones that became tiny or lost most of their area."""
    clipped = boxes.copy()
    clipped[:, [0, 2]] = clipped[:, [0, 2]].clip(0, w)
    clipped[:, [1, 3]] = clipped[:, [1, 3]].clip(0, h)
    cw, ch = clipped[:, 2] - clipped[:, 0], clipped[:, 3] - clipped[:, 1]
    ref = orig_boxes if orig_boxes is not None else boxes
    area0 = (ref[:, 2] - ref[:, 0]) * (ref[:, 3] - ref[:, 1])
    keep = (cw > min_side) & (ch > min_side) & (cw * ch > min_keep * np.maximum(area0, 1e-6))
    return clipped[keep], cls[keep]


def mosaic(samples, size, rng):
    """4 images around a random centre on a 2x canvas, then a random square crop resized to `size`."""
    H, W = size
    canvas = np.full((2 * H, 2 * W, 3), PAD_VALUE, np.uint8)
    xc, yc = int(rng.uniform(0.5 * W, 1.5 * W)), int(rng.uniform(0.5 * H, 1.5 * H))
    all_boxes, all_cls = [], []
    for k, (img, boxes, cls) in enumerate(samples):
        img, boxes, _ = letterbox(img, boxes, size)
        h, w = img.shape[:2]
        # quadrant placement: 0=TL, 1=TR, 2=BL, 3=BR relative to the centre
        x0 = xc - W if k in (0, 2) else xc
        y0 = yc - H if k in (0, 1) else yc
        cx0, cy0 = max(x0, 0), max(y0, 0)
        cx1, cy1 = min(x0 + W, 2 * W), min(y0 + H, 2 * H)
        canvas[cy0:cy1, cx0:cx1] = img[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
        b = boxes + np.array([x0, y0, x0, y0], np.float32)
        # keep only the part of the box inside this image's own cell
        cell = np.array([cx0, cy0, cx1, cy1], np.float32)
        b = np.concatenate([np.maximum(b[:, :2], cell[:2]), np.minimum(b[:, 2:], cell[2:])], 1)
        orig = boxes + np.array([x0, y0, x0, y0], np.float32)
        b, c = _clip_filter(b, cls, 2 * H, 2 * W, orig_boxes=orig)
        all_boxes.append(b)
        all_cls.append(c)
    boxes, cls = np.concatenate(all_boxes), np.concatenate(all_cls)

    # random square crop (side in [1.0, 2.0] x min(size)), centred near the mosaic centre
    side = rng.uniform(1.0, 2.0) * min(H, W)
    cx = np.clip(xc + rng.uniform(-0.25, 0.25) * side, side / 2, 2 * W - side / 2)
    cy = np.clip(yc + rng.uniform(-0.25, 0.25) * side, side / 2, 2 * H - side / 2)
    x0, y0 = int(cx - side / 2), int(cy - side / 2)
    s = int(side)
    crop = canvas[y0:y0 + s, x0:x0 + s]
    f = min(H, W) / s
    nh, nw = max(int(s * f), 1), max(int(s * f), 1)
    out = np.full((H, W, 3), PAD_VALUE, np.uint8)
    out[:nh, :nw] = np.asarray(Image.fromarray(crop).resize((nw, nh), Image.BILINEAR))
    boxes = (boxes - np.array([x0, y0, x0, y0], np.float32)) * f
    boxes, cls = _clip_filter(boxes, cls, nh, nw)
    return out, boxes, cls


def color_jitter(img, rng):
    """Cheap brightness/contrast jitter (stand-in for upstream's HSV augmentation)."""
    a, b = rng.uniform(0.7, 1.3), rng.uniform(-25, 25)
    return np.clip(img.astype(np.float32) * a + b, 0, 255).astype(np.uint8)


def hflip(img, boxes):
    w = img.shape[1]
    boxes = boxes.copy()
    boxes[:, [0, 2]] = w - boxes[:, [2, 0]]
    return img[:, ::-1], boxes


def _to_gt(boxes, cls, max_gt):
    """xyxy boxes -> padded [G,5] (cls,cx,cy,w,h) + valid mask [G]."""
    gt = np.zeros((max_gt, 5), np.float32)
    valid = np.zeros((max_gt,), bool)
    n = min(len(boxes), max_gt)
    if n:
        b = boxes[:n]
        gt[:n, 0] = cls[:n]
        gt[:n, 1:3] = (b[:, :2] + b[:, 2:]) / 2
        gt[:n, 3:5] = b[:, 2:] - b[:, :2]
        valid[:n] = True
    return gt, valid


class Loader:
    """Iterates one epoch of (images [B,H,W,3] BGR f32, gt [B,G,5], valid [B,G], meta).

    meta = (dataset index, letterbox ratio) per image, used to map eval boxes back to the original image.
    """

    def __init__(self, ds, batch_size, size, train=True, use_mosaic=True, max_gt=50,
                 seed=0, workers=4, mosaic_prob=1.0):
        self.ds, self.bs, self.size, self.train = ds, batch_size, tuple(size), train
        self.use_mosaic, self.max_gt, self.seed, self.mosaic_prob = use_mosaic, max_gt, seed, mosaic_prob
        self.pool = ThreadPoolExecutor(workers)
        self.epoch = 0

    def __len__(self):
        n = len(self.ds)
        return n // self.bs if self.train else -(-n // self.bs)

    def _sample(self, i, epoch):
        rng = np.random.RandomState([self.seed, epoch, i])
        if not self.train:
            img, boxes, cls = self.ds.load(i)
            img, boxes, r = letterbox(img, boxes, self.size)
            return img, boxes, cls, r
        if self.use_mosaic and rng.rand() < self.mosaic_prob:
            idx = [i] + list(rng.randint(0, len(self.ds), 3))
            img, boxes, cls = mosaic([self.ds.load(j) for j in idx], self.size, rng)
        else:
            img, boxes, cls = self.ds.load(i)
            img, boxes, _ = letterbox(img, boxes, self.size)
        if rng.rand() < 0.5:
            img, boxes = hflip(img, boxes)
        img = color_jitter(np.ascontiguousarray(img), rng)
        return img, boxes, cls, 1.0

    def __iter__(self):
        epoch, self.epoch = self.epoch, self.epoch + 1
        order = np.arange(len(self.ds))
        if self.train:
            order = np.random.RandomState([self.seed, epoch]).permutation(order)
        for s in range(len(self)):
            idx = order[s * self.bs:(s + 1) * self.bs]
            out = list(self.pool.map(lambda i: self._sample(int(i), epoch), idx))
            imgs = np.stack([o[0][..., ::-1] for o in out]).astype(np.float32)  # RGB -> BGR
            gv = [_to_gt(o[1], o[2], self.max_gt) for o in out]
            yield (imgs, np.stack([g for g, _ in gv]), np.stack([v for _, v in gv]),
                   [(int(i), o[3]) for i, o in zip(idx, out)])
