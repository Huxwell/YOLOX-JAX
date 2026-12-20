import numpy as np

from yolox_jax.data import CocoDataset, Loader, letterbox, mosaic
from yolox_jax.evaluate import average_precision
from yolox_jax.synthetic import make_synthetic_coco

HW = (64, 64)


def _ds(tmp_path, n=8):
    return CocoDataset(*make_synthetic_coco(str(tmp_path), n_images=n))


def test_dataset_and_category_mapping(tmp_path):
    ds = _ds(tmp_path)
    img, boxes, cls = ds.load(0)
    assert img.ndim == 3 and boxes.shape[1] == 4 and set(cls) <= {0, 1, 2}
    assert ds.cat_ids == [1, 2, 3]


def test_letterbox_keeps_aspect(tmp_path):
    img = np.zeros((50, 100, 3), np.uint8)
    out, b, r = letterbox(img, np.array([[0, 0, 100, 50]], np.float32), HW)
    assert out.shape == (64, 64, 3) and r == 0.64
    np.testing.assert_allclose(b, [[0, 0, 64, 32]])


def test_mosaic_boxes_inside(tmp_path):
    ds = _ds(tmp_path)
    for seed in range(20):
        rng = np.random.RandomState(seed)
        img, boxes, cls = mosaic([ds.load(i) for i in range(4)], HW, rng)
        assert img.shape == (64, 64, 3) and len(boxes) == len(cls)
        assert (boxes >= 0).all() and (boxes <= 64 + 1e-3).all()
        assert ((boxes[:, 2] - boxes[:, 0]) > 0).all()


def test_loader_shapes_and_determinism(tmp_path):
    ds = _ds(tmp_path)
    a = next(iter(Loader(ds, 4, HW, seed=1)))
    b = next(iter(Loader(ds, 4, HW, seed=1)))
    imgs, gt, valid, _ = a
    assert imgs.shape == (4, 64, 64, 3) and imgs.dtype == np.float32
    assert gt.shape == (4, 50, 5) and valid.shape == (4, 50)
    np.testing.assert_array_equal(imgs, b[0])
    # padded rows are fully zero
    assert (gt[~valid] == 0).all()
    # eval loader keeps the tail batch
    assert sum(len(m) for *_, m in Loader(ds, 3, HW, train=False)) == 8


def test_ap_perfect_and_empty():
    gts = {0: (np.array([[0, 0, 10, 10], [20, 20, 40, 40]], np.float32), np.array([0, 1]))}
    dets = {0: np.array([[0, 0, 10, 10, 0.9, 0], [20, 20, 40, 40, 0.8, 1]], np.float32)}
    ap, ap50 = average_precision(dets, gts, 2)
    assert ap > 0.99 and ap50 > 0.99
    assert average_precision({0: np.zeros((0, 6), np.float32)}, gts, 2)[0] == 0


def test_train_cli_smoke(tmp_path):
    from yolox_jax.run import main
    ap, ap50 = main(["--synthetic", "--epochs", "2", "--no-aug-epochs", "1", "--batch", "8",
                     "--size", "64", "--out", str(tmp_path / "out")])
    assert 0 <= ap <= 1 and (tmp_path / "out" / "yolox-nano.msgpack").exists()
