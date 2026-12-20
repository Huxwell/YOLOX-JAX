"""COCO-style AP (101-point interpolation, IoU 0.5:0.95), without area ranges / crowd handling."""
import jax
import numpy as np

from .postprocess import postprocess


def _iou_xyxy(a, b):
    tl, br = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(br - tl, 0, None), -1)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (area(a)[:, None] + area(b)[None] - inter + 1e-16)


def average_precision(dets, gts, num_classes, iou_thrs=np.arange(0.5, 0.96, 0.05)):
    """dets: {img: [N,6] x1,y1,x2,y2,score,cls}; gts: {img: ([M,4], [M] cls)}. Returns (AP, AP50)."""
    aps = np.full((len(iou_thrs), num_classes), np.nan)
    for c in range(num_classes):
        n_gt = sum(int((g[1] == c).sum()) for g in gts.values())
        if n_gt == 0:
            continue
        recs = []  # (score, img, box)
        for im, d in dets.items():
            for row in d[d[:, 5] == c]:
                recs.append((row[4], im, row[:4]))
        recs.sort(key=lambda r: -r[0])
        for ti, thr in enumerate(iou_thrs):
            used = {im: np.zeros(int((g[1] == c).sum()), bool) for im, g in gts.items()}
            tp = np.zeros(len(recs))
            for k, (_, im, box) in enumerate(recs):
                g = gts[im][0][gts[im][1] == c]
                if len(g) == 0:
                    continue
                ious = _iou_xyxy(box[None], g)[0]
                ious[used[im]] = -1
                j = ious.argmax()
                if ious[j] >= thr:
                    used[im][j], tp[k] = True, 1
            ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
            rec = ctp / n_gt
            prec = ctp / np.maximum(ctp + cfp, 1e-16)
            prec = np.maximum.accumulate(prec[::-1])[::-1] if len(prec) else prec
            pts = np.linspace(0, 1, 101)
            idx = np.searchsorted(rec, pts, side="left")
            aps[ti, c] = np.mean([prec[i] if i < len(prec) else 0 for i in idx])
    return float(np.nanmean(aps)), float(np.nanmean(aps[0]))


def evaluate(apply_fn, variables, loader, num_classes, conf=0.01, nms_thre=0.65, max_det=100):
    """Runs the model over an eval Loader (train=False) and returns (AP, AP50)."""
    fwd = jax.jit(lambda v, x: apply_fn(v, x, train=False))
    dets, gts = {}, {}
    for imgs, _, _, meta in loader:
        preds = np.asarray(fwd(variables, imgs))
        for (i, r), det in zip(meta, postprocess(preds, conf, nms_thre)):
            _, _, ann = loader.ds.items[i]
            gts[i] = (ann[:, :4], ann[:, 4].astype(int))
            if det is None:
                dets[i] = np.zeros((0, 6), np.float32)
                continue
            score = det[:, 4] * det[:, 5]
            d = np.concatenate([det[:, :4] / r, score[:, None], det[:, 6:7]], 1)
            dets[i] = d[np.argsort(-d[:, 4])[:max_det]]
    return average_precision(dets, gts, num_classes)
