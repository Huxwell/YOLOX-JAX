"""Eval-time postprocessing (numpy; dynamic shapes, runs outside jit)."""
import numpy as np


def nms(boxes, scores, thr):
    """boxes [N,4] xyxy. Returns kept indices."""
    order = scores.argsort()[::-1]
    keep = []
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    while order.size:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        tl = np.maximum(boxes[i, :2], boxes[rest, :2])
        br = np.minimum(boxes[i, 2:], boxes[rest, 2:])
        inter = np.prod(np.clip(br - tl, 0, None), 1)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-16)
        order = rest[iou <= thr]
    return np.array(keep, dtype=np.int64)


def postprocess(pred, conf_thre=0.7, nms_thre=0.45, class_agnostic=False):
    """pred [B,A,5+C] (cx,cy,w,h,obj,cls probs) -> list of [N,7] (x1,y1,x2,y2,obj*cls,cls_conf... as
    upstream: x1,y1,x2,y2,obj,cls_conf,cls_id) or None per image."""
    pred = np.asarray(pred)
    out = []
    for p in pred:
        xyxy = np.concatenate([p[:, :2] - p[:, 2:4] / 2, p[:, :2] + p[:, 2:4] / 2], 1)
        cls_id = p[:, 5:].argmax(1)
        cls_conf = p[np.arange(len(p)), 5 + cls_id]
        keep = p[:, 4] * cls_conf >= conf_thre
        if not keep.any():
            out.append(None)
            continue
        det = np.concatenate([xyxy[keep], p[keep, 4:5], cls_conf[keep, None],
                              cls_id[keep, None].astype(np.float32)], 1)
        score = det[:, 4] * det[:, 5]
        if class_agnostic:
            k = nms(det[:, :4], score, nms_thre)
        else:  # offset boxes per class so classes never overlap
            k = nms(det[:, :4] + det[:, 6:7] * 1e4, score, nms_thre)
        out.append(det[k])
    return out
