"""GT boxes as detections -> BoT-SORT (no ReID) -> TrackEval, on the 19 held-out TRAIN sequences (CPU only).

Re-run of the 2026-11-28 experiment whose output was lost. Same code path as code/media/rerun_gt_as_dets.py:
  detections = every GT box of the frame with score 1.0 ; frame 1 = GT rows of frame 1 ;
  tracking   = code/ltsp/track_from_dets.py (base-code BoTSORT, predict_track3.py defaults, no ReID) ;
  scoring    = code/ltsp/eval_trackeval.py (the repo's TrackEval).
The 19 sequence names are the ones in submissions/partial/trackeval/baseline_heldout.json (same held-out set as
the baseline). Sequences missing on disk are listed and skipped.

  D:\\seminar_env\\envs\\yolov12_botsort\\python.exe queue_dec11_gt.py --ltsp-train D:\\seminar_env\\datasets\\LTS-P\\train
Outputs: F:\\seminar\\results\\gt_as_dets\\ (sequences.txt, tracks/, trackeval.json, RESULTS.md)
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

PY = sys.executable
LTSP = Path(r'F:\seminar\code\ltsp')
OUT = Path(r'F:\seminar\results\gt_as_dets')
WORK = Path(r'D:\seminar_env\runs\gt_as_dets')
HELD_JSON = Path(r'F:\seminar\submissions\partial\trackeval\baseline_heldout.json')
IMG_W, IMG_H = 640, 512  # as in ltsp_build.py


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ltsp-train', default=r'D:\seminar_env\datasets\LTS-P\train')
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    root = Path(a.ltsp_train)
    img_root, lab_root = root / 'TrainImages', root / 'TrainLabels'
    want = sorted(json.loads(HELD_JSON.read_text())['per_seq'])
    have = [s for s in want if (img_root / s).is_dir() and (lab_root / f'{s}.txt').exists()]
    missing = [s for s in want if s not in have]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'sequences.txt').write_text(
        f'held-out sequences requested ({len(want)}): {" ".join(want)}\n'
        f'available and used ({len(have)}): {" ".join(have)}\nmissing ({len(missing)}): {" ".join(missing)}\n')
    if not have:
        raise SystemExit('no held-out sequence on disk')

    ff, dets, gt = WORK / 'first_frame', WORK / 'dets', WORK / 'mot_gt'
    for d in (ff, dets, gt):
        d.mkdir(parents=True, exist_ok=True)
    for s in have:
        lines = [l.strip() for l in (lab_root / f'{s}.txt').read_text().splitlines() if l.strip()]
        (ff / f'{s}.txt').write_text(''.join(l + '\n' for l in lines if l.split(',')[0] == '1'))
        rows = []
        for l in lines:
            v = l.split(',')
            f, x, y, w, h = int(float(v[0])), *map(float, v[2:6])
            rows.append(f'{f},{x},{y},{x + w},{y + h},1.0')
        (dets / f'{s}.txt').write_text('\n'.join(rows) + '\n')
        n = len(list((img_root / s).glob('*.jpg')))
        (gt / s / 'gt').mkdir(parents=True, exist_ok=True)
        (gt / s / 'gt' / 'gt.txt').write_text(''.join(l + '\n' for l in lines))
        (gt / s / 'seqinfo.ini').write_text(f'[Sequence]\nname={s}\nimDir=img1\nframeRate=30\nseqLength={n}\n'
                                             f'imWidth={IMG_W}\nimHeight={IMG_H}\nimExt=.jpg\n')
    seqmap = WORK / 'seqmap.txt'
    seqmap.write_text('name\n' + ''.join(f'{s}\n' for s in have))

    tracks = OUT / 'tracks'
    t = time.time()
    subprocess.run([PY, str(LTSP / 'track_from_dets.py'), '--frames-root', str(img_root), '--first-frame-dir', str(ff),
                    '--dets-dir', str(dets), '--out-dir', str(tracks), '--seqs', *have, '--workers', str(a.workers),
                    '--skip-existing'], check=True)
    tf = WORK / 'trackeval' / 'gt_as_dets'
    (tf / 'gt_as_dets' / 'data').mkdir(parents=True, exist_ok=True)
    for s in have:
        (tf / 'gt_as_dets' / 'data' / f'{s}.txt').write_bytes((tracks / f'{s}.txt').read_bytes())
    js = OUT / 'trackeval.json'
    subprocess.run([PY, str(LTSP / 'eval_trackeval.py'), '--gt-folder', str(gt), '--trackers-folder', str(tf),
                    '--tracker', 'gt_as_dets', '--seqmap', str(seqmap), '--out-json', str(js)], check=True)

    r = json.loads(js.read_text())
    L = ['# GT boxes as detections (BoT-SORT, no ReID), held-out TRAIN sequences', '',
         f'Run {time.strftime("%Y-%m-%d %H:%M")} by code/queue_dec11_gt.py ({time.time() - t:.0f} s). '
         f'Source of every number: `trackeval.json` in this folder.', '',
         f'Sequences: {len(have)} of {len(want)} (list in `sequences.txt`).', '',
         '| sequence | DetA | AssA | HOTA | IDSW |', '|---|---|---|---|---|']
    for s in have:
        c = r['per_seq'][s]
        L.append(f"| {s} | {c['DetA']:.4f} | {c['AssA']:.4f} | {c['HOTA']:.4f} | {c['IDSW']} |")
    c = r['combined']
    L += [f"| **combined** | **{c['DetA']:.4f}** | **{c['AssA']:.4f}** | **{c['HOTA']:.4f}** | **{c['IDSW']}** |", '',
          'Old numbers (2 unnamed sequences, 2026-11-28, no output file): DetA 0.960, AssA 0.573, HOTA 0.741, 84 ID switches.']
    (OUT / 'RESULTS.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
