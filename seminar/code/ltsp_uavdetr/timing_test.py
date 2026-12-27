"""STEP 3a: time detection + no-ReID BoT-SORT on test sequences and extrapolate to the 74,537 test frames.

  * tracking: code/ltsp/track_from_dets.py (same settings as the 0.614 submission); detections = the boxes of our
    0.614 submission (score 0.9), so the number of drones per frame is realistic. First 3 sequences with 3 processes
    (speed of one process), then 16 sequences with 16 processes (real parallel throughput).
  * detection: UAV-DETR with RANDOM weights (speed does not depend on the weights) on the same 3 sequences.
Nothing here is a result; the outputs go to D:\\seminar_env\\tmp\\timing.
"""
import json
import os
import re
import subprocess
import time
from pathlib import Path

PY_UAV = r'D:\seminar_env\envs\uavdetr\python.exe'
PY_BOT = r'D:\seminar_env\envs\yolov12_botsort\python.exe'
CODE = Path(r'F:\seminar\code')
TEST = Path(r'D:\seminar_env\datasets\LTS-P\test')
SUB = Path(r'F:\seminar\submissions\partial\baseline_yolov12\test')
TMP = Path(r'D:\seminar_env\tmp\timing') / time.strftime('%H%M%S')
N_TEST = 74537
ENV = dict(os.environ, PYTHONNOUSERSITE='1', PYTHONIOENCODING='utf-8', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
           MKL_NUM_THREADS='1', YOLO_CONFIG_DIR=r'D:\seminar_env\yolo-config')
THREE = ['C_00', 'T_00', 'BB2_00']


def dets_from_submission(seqs, out):
    out.mkdir(parents=True, exist_ok=True)
    for s in seqs:
        rows = []
        for line in (SUB / f'{s}.txt').read_text().splitlines():
            f, _, x, y, w, h = map(float, line.split(',')[:6])
            rows.append(f'{int(f)},{x:.2f},{y:.2f},{x + w:.2f},{y + h:.2f},0.9\n')
        (out / f'{s}.txt').write_text(''.join(rows))


def run(cmd):
    t = time.time()
    r = subprocess.run(list(map(str, cmd)), env=ENV, capture_output=True, text=True, encoding='utf-8', errors='replace')
    if r.returncode:
        raise SystemExit(r.stdout[-1500:] + r.stderr[-1500:])
    return time.time() - t, r.stdout


def track(seqs, workers, tag):
    dt, out = run([PY_BOT, '-X', 'utf8', CODE / 'ltsp' / 'track_from_dets.py', '--frames-root', TEST / 'TestImages',
                   '--first-frame-dir', TEST / 'TestLabels_FirstFrameOnly', '--dets-dir', TMP / 'dets', '--out-dir', TMP / tag,
                   '--workers', workers, '--seqs', *seqs])
    per = re.findall(r'(\S+): (\d+) frames, \d+ tracker updates, (\d+) rows, ([\d.]+)s', out)
    return dict(workers=workers, wall_s=round(dt, 1), frames=sum(int(p[1]) for p in per),
                per_seq={p[0]: dict(frames=int(p[1]), rows=int(p[2]), s=float(p[3])) for p in per})


def main():
    allseq = sorted(p.name for p in (TEST / 'TestImages').iterdir() if p.is_dir())
    sixteen = allseq[::6][:16]
    dets_from_submission(sorted(set(THREE + sixteen)), TMP / 'dets')
    a = track(THREE, 3, 'three')
    b = track(sixteen, 16, 'sixteen')
    dt, out = run([PY_UAV, '-X', 'utf8', CODE / 'ltsp_uavdetr' / 'detect.py', '--weights',
                   CODE / 'UAVDETR' / 'ultralytics' / 'cfg' / 'models' / 'UAV-DETR.yaml', '--frames-root', TEST / 'TestImages',
                   '--out-dir', TMP / 'uavdetr_random', '--seqs', *THREE])
    det_f = sum(int(x) for x in re.findall(r': (\d+) frames, \d+ boxes', out))
    det_s = sum(float(x) for x in re.findall(r'boxes, ([\d.]+)s', out))
    one = sum(v['frames'] for v in a['per_seq'].values()) / sum(v['s'] for v in a['per_seq'].values())
    par = b['frames'] / b['wall_s']
    r = dict(three_sequences=a, sixteen_sequences=b, detection=dict(frames=det_f, seconds=det_s, fps=round(det_f / det_s, 1)),
             tracking_fps_one_process=round(one, 1), tracking_fps_16_processes=round(par, 1),
             test_frames=N_TEST, est_detection_min=round(N_TEST / (det_f / det_s) / 60, 1),
             est_tracking_min_1_process=round(N_TEST / one / 60, 1), est_tracking_min_16_processes=round(N_TEST / par / 60, 1))
    Path(r'F:\seminar\results\ltsp_uavdetr\timing_estimate.json').write_text(json.dumps(r, indent=1))
    print(json.dumps({k: v for k, v in r.items() if k not in ('three_sequences', 'sixteen_sequences')}, indent=1))
    print({k: (v['frames'], v['s']) for k, v in a['per_seq'].items()})


if __name__ == '__main__':
    main()
