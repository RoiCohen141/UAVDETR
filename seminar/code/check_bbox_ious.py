"""
check_bbox_ious.py -- show that the numpy fallback in BoT-SORT/tracker/matching.py
gives the same IoU matrix as cython_bbox.bbox_overlaps (which cannot be compiled here).

`reference` is a line-by-line pure-Python copy of cython_bbox-0.1.5/src/cython_bbox.pyx.
Run:  D:\\seminar_env\\envs\\yolov12_botsort\\python.exe F:\\seminar\\code\\check_bbox_ious.py
"""
import sys
import numpy as np

sys.path.insert(0, r"F:\seminar\code\YOLOv12-BoT-SORT-ReID\BoT-SORT")
import tracker.matching as m  # noqa: E402

assert not hasattr(m, "cython_bbox"), "unexpected"
print("matching.bbox_ious comes from:", m.bbox_ious.__module__)


def reference(boxes, query_boxes):
    N, K = boxes.shape[0], query_boxes.shape[0]
    overlaps = np.zeros((N, K), dtype=float)
    for k in range(K):
        box_area = (query_boxes[k, 2] - query_boxes[k, 0] + 1) * (query_boxes[k, 3] - query_boxes[k, 1] + 1)
        for n in range(N):
            iw = min(boxes[n, 2], query_boxes[k, 2]) - max(boxes[n, 0], query_boxes[k, 0]) + 1
            if iw > 0:
                ih = min(boxes[n, 3], query_boxes[k, 3]) - max(boxes[n, 1], query_boxes[k, 1]) + 1
                if ih > 0:
                    ua = float((boxes[n, 2] - boxes[n, 0] + 1) * (boxes[n, 3] - boxes[n, 1] + 1) + box_area - iw * ih)
                    overlaps[n, k] = iw * ih / ua
    return overlaps


def rand_boxes(rng, n, scale):
    xy = rng.uniform(0, 640, (n, 2))
    wh = rng.uniform(0.5, scale, (n, 2))     # tiny UAV boxes up to big ones
    return np.hstack([xy, xy + wh])


rng = np.random.default_rng(0)
worst = 0.0
for trial in range(2000):
    a = rand_boxes(rng, rng.integers(1, 30), rng.choice([5, 40, 300]))
    b = rand_boxes(rng, rng.integers(1, 30), rng.choice([5, 40, 300]))
    if trial % 3 == 0:                      # force exact/edge-touching overlaps
        b[: len(a)] = a[: len(b)]
    worst = max(worst, np.abs(reference(a, b) - m.bbox_ious(a, b)).max())

print(f"2000 random cases, max |difference| = {worst:.3e}")
assert worst < 1e-12
print("OK: numpy fallback == cython_bbox formula")
