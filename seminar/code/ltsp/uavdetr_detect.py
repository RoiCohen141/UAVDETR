"""UAV-DETR as a frame-by-frame detector on thermal frames (zero-shot: trained on RGB DUT-Anti-UAV only).

For every frame: read as ONE channel (grayscale), copy it to 3 channels, run the repo's RTDETR predictor
(ultralytics/models/rtdetr/predict.py: square resize to imgsz, one pass, top-300 queries, no NMS), and write
    <out-dir>/<seq>.txt     frame,x1,y1,x2,y2,score      (frame is 1-based, boxes in original pixels)
Run from the uavdetr env (the repo's own modified ultralytics is imported; model code is not changed):
  D:\\seminar_env\\envs\\uavdetr\\python.exe F:\\seminar\\code\\ltsp\\uavdetr_detect.py --weights <best.pt> ^
      --frames-root <dir with <seq>/*.jpg> --out-dir <dets> --imgsz 1280 [--seqs a b c]
GPU is used unless --device cpu (CPU is for plumbing tests only).
"""
import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

REPO = Path(r'F:\seminar\code\UAVDETR')
sys.path.insert(0, str(REPO))
os.environ.setdefault('YOLO_CONFIG_DIR', r'D:\seminar_env\yolo-config')
os.environ.setdefault('TORCH_HOME', r'D:\seminar_env\torch-cache')
warnings.filterwarnings('ignore')

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import ultralytics  # noqa: E402
from ultralytics import RTDETR  # noqa: E402

assert Path(ultralytics.__file__).is_relative_to(REPO), ultralytics.__file__  # the repo's copy, not a pip one


def load_gray3(path):
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)  # 1 channel
    if g is None:
        raise IOError(f'cannot read {path}')
    return np.repeat(g[:, :, None], 3, axis=2)  # copied to 3 channels (cv2 arrays are BGR; all channels equal)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', required=True)
    ap.add_argument('--frames-root', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--seqs', nargs='*', default=None)
    ap.add_argument('--imgsz', type=int, default=1280)
    ap.add_argument('--conf', type=float, default=0.01, help='keep low; the tracker applies its own thresholds')
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--device', default='0')
    ap.add_argument('--half', action='store_true', help='fp16 inference (GPU only)')
    ap.add_argument('--max-frames', type=int, default=0, help='debug: only the first N frames of each sequence')
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seqs = a.seqs or sorted(p.name for p in Path(a.frames_root).iterdir() if p.is_dir())
    model = RTDETR(a.weights)
    half = a.half and a.device != 'cpu'
    print(f'weights {a.weights} | imgsz {a.imgsz} | conf {a.conf} | device {a.device} | half {half} | {len(seqs)} sequences',
          flush=True)
    stats = {}
    for si, seq in enumerate(seqs, 1):
        out = out_dir / f'{seq}.txt'
        if out.exists():
            print(f'[{si}/{len(seqs)}] {seq}: exists, skipped', flush=True)
            continue
        files = sorted(p for p in (Path(a.frames_root) / seq).iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png'))
        if a.max_frames:
            files = files[:a.max_frames]
        t0 = time.time()
        rows = []
        for b in range(0, len(files), a.batch):
            chunk = files[b:b + a.batch]
            imgs = [load_gray3(p) for p in chunk]
            with torch.no_grad():
                results = model.predict(imgs, imgsz=a.imgsz, conf=a.conf, device=a.device, half=half, verbose=False)
            for k, r in enumerate(results):
                fr = b + k + 1
                if r.boxes is None or len(r.boxes) == 0:
                    continue
                xyxy = r.boxes.xyxy.cpu().numpy()
                sc = r.boxes.conf.cpu().numpy()
                for (x1, y1, x2, y2), s in zip(xyxy, sc):
                    rows.append(f'{fr},{x1:.2f},{y1:.2f},{x2:.2f},{y2:.2f},{s:.4f}\n')
        tmp = out.with_suffix('.tmp')
        tmp.write_text(''.join(rows))
        os.replace(tmp, out)
        dt = time.time() - t0
        stats[seq] = dict(frames=len(files), boxes=len(rows), seconds=round(dt, 1), fps=round(len(files) / max(dt, 1e-6), 1))
        print(f'[{si}/{len(seqs)}] {seq}: {len(files)} frames, {len(rows)} boxes, {dt:.0f}s ({stats[seq]["fps"]} fps)', flush=True)
    (out_dir / '_detect_stats.json').write_text(json.dumps(
        dict(weights=a.weights, imgsz=a.imgsz, conf=a.conf, half=half, device=a.device, seqs=stats), indent=1))
    print('done', flush=True)


if __name__ == '__main__':
    main()
