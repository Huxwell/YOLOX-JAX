"""Training entry point:  python -m yolox_jax.run --synthetic --model yolox-nano --epochs 20

Checkpoints are written under --out (default ./outputs, git-ignored)."""
import argparse
import os
import tempfile
import time

import flax.serialization
import jax
import numpy as np

from .data import CocoDataset, Loader
from .evaluate import evaluate
from .model import CONFIGS, build_yolox
from .synthetic import make_synthetic_coco
from .train import cosine_warmup_schedule, create_state, make_optimizer, make_train_step


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--img-dir")
    p.add_argument("--ann-file")
    p.add_argument("--synthetic", action="store_true", help="generate a tiny synthetic dataset")
    p.add_argument("--model", default="yolox-nano", choices=list(CONFIGS))
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--no-aug-epochs", type=int, default=2, help="last N epochs: no mosaic, add L1 loss")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr-per-img", type=float, default=0.01 / 64)
    p.add_argument("--warmup-epochs", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="outputs")
    args = p.parse_args(argv)

    if args.synthetic:
        root = tempfile.mkdtemp(prefix="yolox_syn_")
        args.img_dir, args.ann_file = make_synthetic_coco(root, n_images=32)
    assert args.img_dir and args.ann_file, "pass --img-dir/--ann-file or --synthetic"

    ds = CocoDataset(args.img_dir, args.ann_file)
    hw = (args.size, args.size)
    train_loader = Loader(ds, args.batch, hw, train=True, seed=args.seed)
    eval_loader = Loader(ds, args.batch, hw, train=False)
    steps_per_epoch = len(train_loader)
    total = steps_per_epoch * args.epochs

    model = build_yolox(args.model, ds.num_classes)
    sched = cosine_warmup_schedule(args.lr_per_img * args.batch, total, steps_per_epoch * args.warmup_epochs)
    state = create_state(model, jax.random.PRNGKey(args.seed), hw, make_optimizer(sched))
    step_aug = make_train_step(ds.num_classes, hw, use_l1=False)
    step_noaug = make_train_step(ds.num_classes, hw, use_l1=True)

    print(f"{args.model}: {len(ds)} images, {ds.num_classes} classes, {steps_per_epoch} steps/epoch, CPU={jax.devices()[0]}")
    for epoch in range(args.epochs):
        last = epoch >= args.epochs - args.no_aug_epochs
        train_loader.use_mosaic = not last
        step, t0, agg = (step_noaug if last else step_aug), time.time(), []
        for imgs, gt, valid, _ in train_loader:
            state, aux = step(state, imgs, gt, valid)
            agg.append({k: float(v) for k, v in aux.items()})
        m = {k: np.mean([a[k] for a in agg]) for k in agg[0]}
        print(f"epoch {epoch + 1}/{args.epochs}{' (no-aug)' if last else ''}  loss {m['loss']:.3f}  "
              f"iou {m['iou']:.3f} obj {m['obj']:.3f} cls {m['cls']:.3f}  fg/step {m['num_fg']:.0f}  {time.time() - t0:.1f}s")

    ema_vars = {"params": state.ema_params, "batch_stats": state.ema_stats}
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"{args.model}.msgpack")
    with open(path, "wb") as f:
        f.write(flax.serialization.to_bytes(ema_vars))
    ap, ap50 = evaluate(model.apply, ema_vars, eval_loader, ds.num_classes)
    print(f"saved {path}; EMA eval AP {ap:.3f} AP50 {ap50:.3f}")
    return ap, ap50


if __name__ == "__main__":
    main()
