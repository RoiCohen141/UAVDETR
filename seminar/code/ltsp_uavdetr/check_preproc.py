"""Check that detect.py sees frames like training/val does: same weights, same images (every 10th frame of the 19 held-out
sequences), mAP50-95 from  (A) the repo's own validator  and  (B) the txt boxes that detect.py writes.

B uses the validator's own matching (_process_batch) and AP code (DetMetrics), so only the boxes can differ.
B is reported for all boxes (the like-for-like number, used for PASS/FAIL) and for score > 0.05 (what the tracker run stores).
PASS = |A - B| <= 1.0 point. Exit code 1 on FAIL, so finish.py stops before the test run.

  python check_preproc.py --weights <best.pt> --tag final
"""
import argparse
import datetime as dt
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(r'F:\seminar\code\UAVDETR')
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from ultralytics import RTDETR  # noqa: E402
from ultralytics.models.rtdetr import RTDETRValidator  # noqa: E402
from ultralytics.utils.metrics import DetMetrics  # noqa: E402

DET = Path(r'D:\seminar_env\datasets\LTSP_det')
FRAMES = r'D:\seminar_env\datasets\LTS-P\train\TrainImages'
RES = Path(r'F:\seminar\results\ltsp_uavdetr')
W, H, STEP = 640, 512, 10


def metric_from_txt(folder, conf):
    v = RTDETRValidator(args=dict(model='x', task='detect'))
    v.device = torch.device('cpu')
    stats, n_img = [], 0
    for lab in sorted((DET / 'labels' / 'val').glob('*.txt')):
        seq, stem = lab.stem.rsplit('_', 1)
        if seq not in CACHE.setdefault(folder, {}):
            d = np.loadtxt(Path(folder) / f'{seq}.txt', delimiter=',', ndmin=2).reshape(-1, 6)
            CACHE[folder][seq] = {int(f): d[d[:, 0] == f] for f in np.unique(d[:, 0])}
        d = CACHE[folder][seq].get(int(stem) + 1, np.zeros((0, 6)))  # detect.py numbers frames from 1
        d = d[d[:, 5] > conf]
        g = np.array([list(map(float, l.split())) for l in lab.read_text().splitlines()]).reshape(-1, 5)
        cx, cy, w, h = g[:, 1] * W, g[:, 2] * H, g[:, 3] * W, g[:, 4] * H
        gt = torch.tensor(np.stack([g[:, 0], cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1), dtype=torch.float32)
        p = torch.tensor(np.concatenate([d[:, 1:6], np.zeros((len(d), 1))], 1), dtype=torch.float32)
        ok = v._process_batch(p, gt) if len(p) and len(gt) else torch.zeros(len(p), v.niou, dtype=torch.bool)
        stats.append((ok, p[:, 4], p[:, 5], gt[:, 0]))
        n_img += 1
    m = DetMetrics(plot=False)
    m.names = {0: 'UAV'}
    m.process(*[torch.cat(x, 0).numpy() for x in zip(*stats)])
    return dict(images=n_img, mAP50=float(m.box.map50), mAP50_95=float(m.box.map))


CACHE = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', required=True)
    ap.add_argument('--tag', required=True)
    a = ap.parse_args()
    seqs = sorted({p.stem.rsplit('_', 1)[0] for p in (DET / 'labels' / 'val').glob('*.txt')})
    out = Path(r'D:\seminar_env\tmp\check_preproc') / f'{a.tag}_{dt.datetime.now():%H%M%S}'
    subprocess.run([sys.executable, '-X', 'utf8', str(Path(__file__).with_name('detect.py')), '--weights', a.weights, '--frames-root',
                    FRAMES, '--out-dir', str(out), '--conf', '0', '--every', str(STEP), '--seqs', *seqs], check=True,
                   stdout=subprocess.DEVNULL)
    r = RTDETR(a.weights).val(data=str(DET / 'ltsp_det.yaml'), split='val', imgsz=640, batch=16, workers=4, plots=False,
                              project=r'D:\seminar_env\tmp\check_preproc', name=f'val_{a.tag}', exist_ok=True)
    A = dict(mAP50=float(r.box.map50), mAP50_95=float(r.box.map))
    B, B05 = metric_from_txt(str(out), 0.0), metric_from_txt(str(out), 0.05)
    diff = 100 * (B['mAP50_95'] - A['mAP50_95'])
    ok = abs(diff) <= 1.0
    s = dict(weights=a.weights, time=f'{dt.datetime.now():%Y-%m-%d %H:%M:%S}', validator=A, detect_py_all_boxes=B,
             detect_py_conf_over_0_05=B05, diff_points_all_boxes=round(diff, 3),
             diff_points_conf_0_05=round(100 * (B05['mAP50_95'] - A['mAP50_95']), 3), result='PASS' if ok else 'FAIL')
    (RES / f'preproc_check_{a.tag}.json').write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1), flush=True)
    with open(RES / 'PROGRESS.md', 'a', encoding='utf-8') as f:
        f.write(f'- {dt.datetime.now():%H:%M} PREPROC CHECK {a.tag}: {s["result"]}, mAP50-95 validator {A["mAP50_95"]:.4f} vs detect.py '
                f'{B["mAP50_95"]:.4f} (diff {diff:+.2f} points), source preproc_check_{a.tag}.json\n')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
