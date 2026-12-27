"""Validate tracker txt files against the test set, then (optionally) build the submission zip.

Checks per sequence (errors stop the zip, warnings are only printed):
  * one <seq>.txt for every test sequence, nothing else in the folder
  * every row has 9 comma-separated numbers: frame,id,x,y,w,h,conf,class,vis ; finite, w>0, h>0
  * frame ids are integers in 1..number_of_frames ; no id appears twice in one frame
  * frame 1 contains the first-frame ground-truth boxes (competition gives them; predict_track3.py copies them)
The zip has the txt files directly at its root (no sub-folder), like the base code's submit/track3/test/ folder.
NOTE: the Codabench page of the competition was not readable by script (bot challenge); if its "Evaluation"
tab asks for another layout, rebuild the zip from the same txt files.

  python check_submission.py --dir <txt folder> --frames-root <test frames> --first-frame-dir <labels> [--zip out.zip]
"""
import argparse
import math
import zipfile
from pathlib import Path

from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    ap.add_argument('--frames-root', required=True)
    ap.add_argument('--first-frame-dir', required=True)
    ap.add_argument('--zip', default=None)
    a = ap.parse_args()

    seqs = sorted(p.name for p in Path(a.frames_root).iterdir() if p.is_dir())
    have = {p.name for p in Path(a.dir).iterdir() if p.is_file()}
    errors, warns = [], []
    missing = [s for s in seqs if f'{s}.txt' not in have]
    extra = sorted(have - {f'{s}.txt' for s in seqs})
    if missing:
        errors.append(f'missing {len(missing)} sequences: {missing[:8]}...')
    if extra:
        errors.append(f'unexpected files: {extra[:8]}')
    total_rows = 0
    for s in seqs:
        f = Path(a.dir) / f'{s}.txt'
        if not f.exists():
            continue
        frames = sorted(q for q in (Path(a.frames_root) / s).iterdir() if q.suffix.lower() in ('.jpg', '.jpeg', '.png'))
        n = len(frames)
        W, H = Image.open(frames[0]).size
        per_frame, rows = {}, 0
        for ln, line in enumerate(f.read_text().splitlines(), 1):
            v = line.strip().split(',')
            if len(v) != 9:
                errors.append(f'{s}:{ln}: {len(v)} fields (need 9)')
                break
            try:
                fr, tid = int(float(v[0])), int(float(v[1]))
                x, y, w, h = map(float, v[2:6])
                float(v[6]); float(v[7]); float(v[8])
            except ValueError:
                errors.append(f'{s}:{ln}: not numeric: {line[:60]}')
                break
            if not all(math.isfinite(t) for t in (x, y, w, h)) or w <= 0 or h <= 0:
                errors.append(f'{s}:{ln}: bad box {line[:60]}')
                break
            if not 1 <= fr <= n:
                errors.append(f'{s}:{ln}: frame {fr} outside 1..{n}')
                break
            if tid in per_frame.setdefault(fr, {}):
                errors.append(f'{s}:{ln}: id {tid} twice in frame {fr}')
                break
            per_frame[fr][tid] = (x, y, w, h)
            rows += 1
            if x + w < 0 or y + h < 0 or x > W or y > H:
                warns.append(f'{s}:{ln}: box fully outside the {W}x{H} image')
        total_rows += rows
        gt = [list(map(float, l.split(',')[2:6])) for l in (Path(a.first_frame_dir) / f'{s}.txt').read_text().splitlines() if l.strip()]
        f1 = list(per_frame.get(1, {}).values())
        unmatched = [g for g in gt if not any(max(abs(g[i] - b[i]) for i in range(4)) < 0.6 for b in f1)]
        if unmatched:
            warns.append(f'{s}: {len(unmatched)}/{len(gt)} first-frame GT boxes not in frame 1 of the output')
        if rows == 0:
            warns.append(f'{s}: empty file')
    print(f'{len(seqs)} test sequences, {len(have)} files, {total_rows} rows')
    for w in warns[:25]:
        print('  warning:', w)
    if len(warns) > 25:
        print(f'  ... {len(warns) - 25} more warnings')
    for e in errors[:25]:
        print('  ERROR:', e)
    if errors:
        raise SystemExit(f'{len(errors)} errors: not creating a zip')
    if a.zip:
        out = Path(a.zip)
        out.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
            for s in seqs:
                z.write(Path(a.dir) / f'{s}.txt', arcname=f'{s}.txt')
        with zipfile.ZipFile(out) as z:
            assert z.testzip() is None and len(z.namelist()) == len(seqs)
        print(f'wrote {out} ({out.stat().st_size / 1e6:.2f} MB, {len(seqs)} files at the zip root)')
    print('submission check OK')


if __name__ == '__main__':
    main()
