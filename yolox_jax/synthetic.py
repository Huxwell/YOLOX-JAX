"""Tiny synthetic COCO-format detection dataset (coloured shapes on noise), for tests and smoke runs."""
import json
import os

import numpy as np
from PIL import Image, ImageDraw

COLORS = [(230, 40, 40), (40, 200, 60), (50, 80, 240), (240, 220, 40)]


def make_synthetic_coco(root, n_images=16, num_classes=3, seed=0, size=(112, 96)):
    """Writes root/images/*.png and root/annotations.json. Returns (img_dir, ann_file).

    Category ids start at 1 (like COCO's non-contiguous ids) so id->index mapping is exercised.
    """
    assert num_classes <= len(COLORS)
    rng = np.random.RandomState(seed)
    img_dir = os.path.join(root, "images")
    os.makedirs(img_dir, exist_ok=True)
    images, anns = [], []
    for i in range(n_images):
        w, h = size[0] + rng.randint(-10, 11), size[1] + rng.randint(-10, 11)
        arr = rng.randint(90, 130, (h, w, 3)).astype(np.uint8)
        img = Image.fromarray(arr)
        d = ImageDraw.Draw(img)
        for _ in range(rng.randint(1, 4)):
            bw, bh = rng.randint(18, 40), rng.randint(18, 40)
            x, y = rng.randint(0, w - bw), rng.randint(0, h - bh)
            c = rng.randint(num_classes)
            if c % 2 == 0:
                d.rectangle([x, y, x + bw, y + bh], fill=COLORS[c])
            else:
                d.ellipse([x, y, x + bw, y + bh], fill=COLORS[c])
            anns.append(dict(id=len(anns), image_id=i, category_id=c + 1, iscrowd=0,
                             bbox=[float(x), float(y), float(bw), float(bh)], area=float(bw * bh)))
        name = f"{i:04d}.png"
        img.save(os.path.join(img_dir, name))
        images.append(dict(id=i, file_name=name, width=w, height=h))
    ann_file = os.path.join(root, "annotations.json")
    with open(ann_file, "w") as f:
        json.dump(dict(images=images, annotations=anns,
                       categories=[dict(id=c + 1, name=f"c{c}") for c in range(num_classes)]), f)
    return img_dir, ann_file
