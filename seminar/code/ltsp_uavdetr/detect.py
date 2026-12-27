"""UAV-DETR detections for whole sequences: <out-dir>/<seq>.txt = frame,x1,y1,x2,y2,score (frame from 1, original pixels).

Same as code/ltsp/uavdetr_detect.py (repo's RTDETR predictor, stretch to imgsz x imgsz, top-300 queries, no NMS), but
frames are read as 3-channel BGR exactly like in training, and they are read ahead by threads so the GPU does not wait.
Finished sequences are skipped, so it can be restarted.
"""
import argparse
import json
import os
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(r'F:\seminar\code\UAVDETR')
sys.path.insert(0, str(REPO))
warnings.filterwarnings('ignore')

import cv2  # noqa: E402
import torch  # noqa: E402
from ultralytics import RTDETR  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', required=True, help='.pt, or the model .yaml = random weights (speed test only)')
    ap.add_argument('--frames-root', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--seqs', nargs='*', default=None)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--conf', type=float, default=0.05)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--every', type=int, default=1, help='only every Nth frame (check_preproc.py); frame numbers stay the original ones')
    ap.add_argument('--half', action='store_true', help='fp16; crashes on trained checkpoints (wavelet filters stay fp32), so the default is fp32 = training/val')
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seqs = a.seqs or sorted(p.name for p in Path(a.frames_root).iterdir() if p.is_dir())
    model = RTDETR(a.weights)
    pool = ThreadPoolExecutor(8)
    stats, t_all = {}, time.time()
    for si, seq in enumerate(seqs, 1):
        out = out_dir / f'{seq}.txt'
        if out.exists():
            continue
        files = sorted((Path(a.frames_root) / seq).glob('*.jpg'))[::a.every]
        t0, rows, nxt = time.time(), [], None
        load = lambda b: [pool.submit(cv2.imread, str(p)) for p in files[b:b + a.batch]]  # noqa: E731
        nxt = load(0)
        for b in range(0, len(files), a.batch):
            cur, nxt = nxt, load(b + a.batch)
            imgs = [f.result() for f in cur]
            assert all(i is not None for i in imgs), (seq, b)
            with torch.no_grad():
                res = model.predict(imgs, imgsz=a.imgsz, conf=a.conf, device='0', half=a.half, verbose=False)
            assert len(res) == len(imgs)
            for k, r in enumerate(res):
                if r.boxes is None or len(r.boxes) == 0:
                    continue
                for (x1, y1, x2, y2), s in zip(r.boxes.xyxy.cpu().tolist(), r.boxes.conf.cpu().tolist()):
                    rows.append(f'{(b + k) * a.every + 1},{x1:.2f},{y1:.2f},{x2:.2f},{y2:.2f},{s:.4f}\n')
        tmp = out.with_suffix('.tmp')
        tmp.write_text(''.join(rows))
        os.replace(tmp, out)
        d = time.time() - t0
        stats[seq] = dict(frames=len(files), boxes=len(rows), seconds=round(d, 1))
        print(f'[{si}/{len(seqs)}] {seq}: {len(files)} frames, {len(rows)} boxes, {d:.1f}s ({len(files) / d:.0f} fps)', flush=True)
    n = sum(s['frames'] for s in stats.values())
    print(f'done: {n} frames in {time.time() - t_all:.0f}s', flush=True)
    (out_dir.parent / f'{out_dir.name}_stats.json').write_text(json.dumps(
        dict(weights=a.weights, imgsz=a.imgsz, conf=a.conf, batch=a.batch, seqs=stats), indent=1))


if __name__ == '__main__':
    main()
