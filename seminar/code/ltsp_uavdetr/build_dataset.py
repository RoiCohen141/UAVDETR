"""STEP 1: LTS-P train data -> Ultralytics detection format, 1 class (UAV). CPU only, idempotent, deletes nothing.

  train = the 83 train sequences that are NOT in results/gt_as_dets/sequences.txt, every Nth frame with >= 1 box
  val   = every 10th frame of the 19 held-out sequences (frames without a box are kept: they test false positives)
Images are hard links to the extracted frames (no copy). Labels: frame,id,x,y,w,h,... (x,y = top-left, frame 1 = 00000.jpg)
-> 'cls cx cy w h' normalized by the frame size, boxes clipped to the frame.

  D:\\seminar_env\\envs\\uavdetr\\python.exe -I -X utf8 F:\\seminar\\code\\ltsp_uavdetr\\build_dataset.py --every 9
"""
import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np

FRAMES = Path(r'D:\seminar_env\datasets\LTS-P\train\TrainImages')
LABELS = Path(r'F:\seminar\data\ltsp_train_labels')
HELD_LIST = Path(r'F:\seminar\results\gt_as_dets\sequences.txt')
OUT = Path(r'D:\seminar_env\datasets\LTSP_det')
REPORT = Path(r'F:\seminar\results\ltsp_uavdetr')


def held_out():
    line = [l for l in HELD_LIST.read_text(encoding='utf-8-sig').splitlines() if l.startswith('available and used')][0]
    s = line.split(':', 1)[1].split()
    assert len(s) == 19, s
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--every', type=int, default=9)
    ap.add_argument('--val-every', type=int, default=10)
    a = ap.parse_args()

    seqs = sorted(p.name for p in FRAMES.iterdir() if p.is_dir())
    held = held_out()
    train = [s for s in seqs if s not in held]
    assert len(seqs) == 102 and len(train) == 83 and set(held) <= set(seqs)

    stats = dict(every=a.every, val_every=a.val_every, held_out=held, train_sequences=train, splits={})
    for split, names, step in (('train', train, a.every), ('val', held, a.val_every)):
        (OUT / 'images' / split).mkdir(parents=True, exist_ok=True)
        (OUT / 'labels' / split).mkdir(parents=True, exist_ok=True)
        n_img = n_box = n_empty = n_bad = 0
        max_box, px = 0, []
        for s in names:
            files = sorted((FRAMES / s).glob('*.jpg'))
            H, W = cv2.imread(str(files[0])).shape[:2]
            assert (W, H) == (640, 512), (s, W, H)
            d = np.loadtxt(LABELS / f'{s}.txt', delimiter=',', ndmin=2)
            assert d[:, 0].min() >= 1 and d[:, 0].max() <= len(files), s
            for i in range(0, len(files), step):
                g = d[d[:, 0] == i + 1][:, 2:6]  # frame ids start at 1, files at 00000.jpg
                x1, y1 = g[:, 0].clip(0, W), g[:, 1].clip(0, H)
                x2, y2 = (g[:, 0] + g[:, 2]).clip(0, W), (g[:, 1] + g[:, 3]).clip(0, H)
                ok = (x2 - x1 > 1) & (y2 - y1 > 1)
                n_bad += int((~ok).sum())
                x1, y1, x2, y2 = x1[ok], y1[ok], x2[ok], y2[ok]
                if len(x1) == 0:
                    n_empty += 1
                    if split == 'train':
                        continue
                name = f'{s}_{files[i].stem}'
                img = OUT / 'images' / split / f'{name}.jpg'
                if not img.exists():
                    os.link(files[i], img)
                (OUT / 'labels' / split / f'{name}.txt').write_text(''.join(
                    f'0 {(l + r) / 2 / W:.6f} {(t + b) / 2 / H:.6f} {(r - l) / W:.6f} {(b - t) / H:.6f}\n'
                    for l, t, r, b in zip(x1, y1, x2, y2)))
                n_img += 1
                n_box += len(x1)
                max_box = max(max_box, len(x1))
                px += np.sqrt((x2 - x1) * (y2 - y1)).tolist()
        stats['splits'][split] = dict(sequences=len(names), images=n_img, boxes=n_box, frames_without_box=n_empty,
                                      dropped_tiny_boxes=n_bad, max_boxes_per_image=max_box,
                                      median_sqrt_area_px=round(float(np.median(px)), 2))
        print(split, stats['splits'][split], flush=True)
    (OUT / 'ltsp_det.yaml').write_text(
        '# LTS-P train data only (Zenodo 15853476), built by code/ltsp_uavdetr/build_dataset.py\n'
        f'path: {OUT.as_posix()}\ntrain: images/train\nval: images/val\n\nnc: 1\nnames:\n  0: UAV\n')
    (REPORT / 'dataset_stats.json').write_text(json.dumps(stats, indent=1))

    # visual check of the frame <-> label mapping: 1 picture with 4 frames, GT drawn in green
    tiles = []
    for s, i in ((train[0], 0), (train[40], 45 * 9), (held[0], 300), (held[11], 500)):
        files = sorted((FRAMES / s).glob('*.jpg'))
        im = cv2.imread(str(files[i]))
        d = np.loadtxt(LABELS / f'{s}.txt', delimiter=',', ndmin=2)
        for x, y, w, h in d[d[:, 0] == i + 1][:, 2:6]:
            cv2.rectangle(im, (int(x) - 2, int(y) - 2), (int(x + w) + 2, int(y + h) + 2), (0, 255, 0), 1)
        cv2.putText(im, f'{s} frame {i + 1}', (5, 15), 0, 0.5, (0, 255, 255), 1)
        tiles.append(im)
    cv2.imwrite(str(REPORT / 'label_check.jpg'), np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]))
    print('done', flush=True)


if __name__ == '__main__':
    main()
