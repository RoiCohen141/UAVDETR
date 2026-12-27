"""BoT-SORT on pre-computed detections -> competition txt files (CPU only, no model needed).

Why this exists: BoT-SORT-ReID's tools/predict_track3.py couples the YOLOv12 detector and the tracker in one
script and hard-codes cuda:0. To plug a different detector (UAV-DETR, which lives in another env with a modified
ultralytics) into *the same tracker*, detections are stored first (uavdetr_detect.py) and tracked here.
The loop below mirrors predict_track3.py line by line (the base code itself is not modified):
  * tracker = tracker.mc_bot_sort.BoTSORT(opt, frame_rate=30.0), one per sequence
  * frame 1 uses the first-frame ground-truth boxes (TestLabels_FirstFrameOnly) as detections, score 1
  * tracker.update() is only called when a frame has >=1 detection (same quirk as predict_track3.py)
  * boxes with w*h <= min_box_area are dropped; rows are  frame,id,x,y,w,h,1,1,1  (rounded to 2 decimals)
Defaults = predict_track3.py defaults / run_track3.sh: track_buffer 60, high 0.3, low 0.05, new 0.4, match 0.7,
conf-thres 0.09, min_box_area 10, CMC sparseOptFlow, no ReID.

Run with the base-code env, e.g.
  D:\\seminar_env\\envs\\yolov12_botsort\\python.exe F:\\seminar\\code\\ltsp\\track_from_dets.py ^
     --frames-root <dir with <seq>/*.jpg> --first-frame-dir <dir with <seq>.txt> --dets-dir <dets> --out-dir <out>
"""
import argparse
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

BOT = Path(r'F:\seminar\code\YOLOv12-BoT-SORT-ReID\BoT-SORT')


def make_opt(a):
    return SimpleNamespace(
        track_high_thresh=a.track_high_thresh, track_low_thresh=a.track_low_thresh,
        new_track_thresh=a.new_track_thresh, track_buffer=a.track_buffer, match_thresh=a.match_thresh,
        aspect_ratio_thresh=1.6, min_box_area=a.min_box_area, mot20=False, cmc_method='sparseOptFlow',
        with_reid=False, fast_reid_config=None, fast_reid_weights=None, proximity_thresh=0.5,
        appearance_thresh=0.25, name='exp', ablation=False, device='cpu', jde=False)


def read_first_frame(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        v = line.strip().split(',')
        if len(v) < 6:
            continue
        x, y, w, h = map(float, v[2:6])
        rows.append([x, y, x + w, y + h, 1.0, 0.0])
    return np.array(rows, dtype=np.float32).reshape(-1, 6)


def read_dets(path, conf_thres):
    """frame,x1,y1,x2,y2,score  ->  {frame: (n,6) float32 [x1,y1,x2,y2,score,cls=0]}"""
    out = {}
    if not Path(path).exists():
        return out
    d = np.loadtxt(path, delimiter=',', dtype=np.float64, ndmin=2)
    if d.size == 0:
        return out
    d = d[d[:, 5] >= conf_thres]
    for f in np.unique(d[:, 0]).astype(int):
        m = d[d[:, 0] == f]
        out[f] = np.concatenate([m[:, 1:6], np.zeros((len(m), 1))], axis=1).astype(np.float32)
    return out


def run_seq(job):
    seq, a = job
    cv2.setNumThreads(1)
    sys.path.insert(0, str(BOT))
    os.chdir(BOT)
    from tracker.mc_bot_sort import BoTSORT
    t0 = time.time()
    frames_dir = Path(a.frames_root) / seq
    files = sorted(p for p in frames_dir.iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png'))
    prior = read_first_frame(Path(a.first_frame_dir) / f'{seq}.txt')
    dets = read_dets(Path(a.dets_dir) / f'{seq}.txt', a.conf_thres) if not a.gt_as_dets else {}
    tracker = BoTSORT(make_opt(a), frame_rate=30.0)
    res = []
    n_updates = 0
    for idx0, p in enumerate(files):
        idx = idx0 + 1
        det = prior if idx0 == 0 else dets.get(idx, np.zeros((0, 6), np.float32))
        if len(det) == 0:  # predict_track3.py: pred[0].numel()==0 -> tracker is not updated, no rows
            continue
        im0 = cv2.imread(str(p))
        targets, _ = tracker.update(det, im0)
        n_updates += 1
        for t in targets:
            tlwh = t.tlwh
            if tlwh[2] * tlwh[3] > a.min_box_area:
                res.append([idx, t.track_id, round(float(tlwh[0]), 2), round(float(tlwh[1]), 2),
                            round(float(tlwh[2]), 2), round(float(tlwh[3]), 2), 1, 1, 1])
    out = Path(a.out_dir) / f'{seq}.txt'
    tmp = out.with_suffix('.tmp')
    tmp.write_text(''.join(','.join(map(str, r)) + '\n' for r in res))
    os.replace(tmp, out)
    return seq, len(files), n_updates, len(res), time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames-root', required=True)
    ap.add_argument('--first-frame-dir', required=True)
    ap.add_argument('--dets-dir', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--seqs', nargs='*', default=None, help='sequence names (default: all folders in frames-root)')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--conf-thres', type=float, default=0.09)
    ap.add_argument('--track_high_thresh', type=float, default=0.3)
    ap.add_argument('--track_low_thresh', type=float, default=0.05)
    ap.add_argument('--new_track_thresh', type=float, default=0.4)
    ap.add_argument('--track_buffer', type=int, default=60)
    ap.add_argument('--match_thresh', type=float, default=0.7)
    ap.add_argument('--min_box_area', type=float, default=10)
    ap.add_argument('--gt-as-dets', action='store_true', help='plumbing test: only first-frame GT, no detections')
    ap.add_argument('--skip-existing', action='store_true')
    a = ap.parse_args()

    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    seqs = a.seqs or sorted(p.name for p in Path(a.frames_root).iterdir() if p.is_dir())
    if a.skip_existing:
        seqs = [s for s in seqs if not (Path(a.out_dir) / f'{s}.txt').exists()]
    print(f'tracking {len(seqs)} sequences with {a.workers} workers -> {a.out_dir}', flush=True)
    t0 = time.time()
    with mp.get_context('spawn').Pool(a.workers) as pool:
        for seq, nf, nu, nr, dt in pool.imap_unordered(run_seq, [(s, a) for s in seqs]):
            print(f'  {seq}: {nf} frames, {nu} tracker updates, {nr} rows, {dt:.1f}s', flush=True)
    print(f'done in {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
