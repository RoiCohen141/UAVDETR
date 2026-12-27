"""Prepare DUT-Anti-UAV (detection, RGB) for UAV-DETR / Ultralytics.

Input : <root>/raw/{train,val,test}.zip  (official Google Drive files from github.com/wangdongdut/DUT-Anti-UAV)
        each zip = <split>/img/*.jpg + <split>/xml/*.xml (Pascal VOC, class "UAV")
Output: <root>/images/<split>/*.jpg, <root>/labels/<split>/*.txt (YOLO: "0 cx cy w h", normalized), <root>/xml/<split>/*.xml
        <yaml>  (dataset file for model.train / model.val)
        sanity check: boxes drawn on N random train images + box-size stats

Official split is kept as is (train/val/test zips -> train/val/test).
Run with:  D:\\seminar_env\\envs\\uavdetr\\python.exe -I F:\\seminar\\code\\prepare_dut_anti_uav.py
"""
import argparse
import collections
import random
import shutil
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

SPLITS = ('train', 'val', 'test')
CLASS = 'UAV'


def extract(zip_path: Path, root: Path, split: str):
    """img/ -> images/<split>/, xml/ -> xml/<split>/ (only basenames are used: no path traversal)."""
    dst = {'img': root / 'images' / split, 'xml': root / 'xml' / split}
    if all(d.exists() and any(d.iterdir()) for d in dst.values()):
        return
    for d in dst.values():
        d.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            parts = info.filename.replace('\\', '/').split('/')
            kind = next((p for p in parts[:-1] if p in dst), None)
            name = Path(parts[-1]).name
            if kind is None or not name or name.startswith('.'):
                print(f'  skip unexpected zip member: {info.filename}')
                continue
            with z.open(info) as src, open(dst[kind] / name, 'wb') as out:
                shutil.copyfileobj(src, out)


def convert(root: Path, split: str, stats: dict):
    img_dir, xml_dir, lab_dir = root / 'images' / split, root / 'xml' / split, root / 'labels' / split
    lab_dir.mkdir(parents=True, exist_ok=True)
    s = collections.Counter()
    boxes = []  # (w_px, h_px, img_w, img_h)
    xmls = {p.stem: p for p in xml_dir.glob('*.xml')}
    for img in sorted(img_dir.glob('*.jpg')):
        s['images'] += 1
        with Image.open(img) as im:
            W, H = im.size
        lines = []
        x = xmls.pop(img.stem, None)
        if x is None:
            s['images_without_xml'] += 1
        else:
            r = ET.parse(x).getroot()
            sz = r.find('size')
            if sz is not None and (int(float(sz.findtext('width', 0))), int(float(sz.findtext('height', 0)))) != (W, H):
                s['xml_size_mismatch'] += 1
            for o in r.iter('object'):
                name = (o.findtext('name') or '').strip()
                if name != CLASS:
                    s[f'other_class:{name}'] += 1
                b = o.find('bndbox')
                x1, y1, x2, y2 = (float(b.findtext(k)) for k in ('xmin', 'ymin', 'xmax', 'ymax'))
                cx1, cy1, cx2, cy2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
                if (cx1, cy1, cx2, cy2) != (x1, y1, x2, y2):
                    s['boxes_clipped'] += 1
                w, h = cx2 - cx1, cy2 - cy1
                if w <= 1 or h <= 1:
                    s['boxes_dropped_degenerate'] += 1
                    continue
                lines.append(f'0 {(cx1 + w / 2) / W:.6f} {(cy1 + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}')
                boxes.append((w, h, W, H))
        if not lines:
            s['images_without_boxes'] += 1
        s['boxes'] += len(lines)
        (lab_dir / f'{img.stem}.txt').write_text('\n'.join(lines) + ('\n' if lines else ''))
    s['xml_without_image'] = len(xmls)
    stats[split] = (s, np.array(boxes, dtype=float).reshape(-1, 4))


def box_report(name, b):
    w, h, W, H = b.T
    area = w * h
    long_side = np.maximum(W, H)
    r640 = 640 / long_side  # Ultralytics letterbox: long side -> 640
    print(f'  {name:6s} boxes={len(b):6d} | median w x h = {np.median(w):.0f} x {np.median(h):.0f} px'
          f' | <32x32 (area<1024): {100 * np.mean(area < 32 ** 2):5.1f}%'
          f' | COCO small/medium/large: {100 * np.mean(area < 32 ** 2):.1f}/'
          f'{100 * np.mean((area >= 32 ** 2) & (area < 96 ** 2)):.1f}/{100 * np.mean(area >= 96 ** 2):.1f}%'
          f' | at 640 input: median {np.median(w * r640):.0f} x {np.median(h * r640):.0f} px,'
          f' <32x32 {100 * np.mean(area * r640 ** 2 < 32 ** 2):.1f}%')


def draw(root: Path, out: Path, n: int, seed: int):
    out.mkdir(parents=True, exist_ok=True)
    imgs = sorted((root / 'images' / 'train').glob('*.jpg'))
    for img in random.Random(seed).sample(imgs, n):
        im = cv2.imread(str(img))
        H, W = im.shape[:2]
        t = max(2, round(max(W, H) / 400))
        for line in (root / 'labels' / 'train' / f'{img.stem}.txt').read_text().split('\n'):
            if not line.strip():
                continue
            _, cx, cy, w, h = map(float, line.split())
            x1, y1 = int((cx - w / 2) * W), int((cy - h / 2) * H)
            x2, y2 = int((cx + w / 2) * W), int((cy + h / 2) * H)
            cv2.rectangle(im, (x1, y1), (x2, y2), (0, 0, 255), t)
            cv2.putText(im, f'UAV {x2 - x1}x{y2 - y1}', (x1, max(12 * t, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4 * t, (0, 0, 255), t)
        cv2.putText(im, f'train/{img.name}  {W}x{H}', (5, 15 * t), cv2.FONT_HERSHEY_SIMPLEX, 0.4 * t, (0, 255, 255), t)
        cv2.imwrite(str(out / f'train_{img.stem}.jpg'), im)
        print(f'  wrote {out / f"train_{img.stem}.jpg"}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=r'D:\seminar_env\datasets\DUT-Anti-UAV')
    ap.add_argument('--yaml', default=r'D:\seminar_env\datasets\dut_anti_uav.yaml')
    ap.add_argument('--yaml-copy', default=r'F:\seminar\code\UAVDETR\datasets\dut_anti_uav.yaml')
    ap.add_argument('--check-dir', default=r'F:\seminar\results\dut_check')
    ap.add_argument('--n', type=int, default=6)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    root = Path(a.root)

    stats = {}
    for split in SPLITS:
        print(f'[{split}] extract + convert')
        extract(root / 'raw' / f'{split}.zip', root, split)
        convert(root, split, stats)

    print('\n=== counts per split (official split) ===')
    for split in SPLITS:
        s, _ = stats[split]
        extra = {k: v for k, v in s.items() if k not in ('images', 'boxes') and v}
        print(f'  {split:6s} images={s["images"]:6d} boxes={s["boxes"]:6d}  {extra}')
    tot = sum(stats[sp][0]['images'] for sp in SPLITS)
    print(f'  total  images={tot}')

    print('\n=== box sizes (original pixels; small = COCO definition, area < 32*32) ===')
    for split in SPLITS:
        box_report(split, stats[split][1])
    box_report('all', np.concatenate([stats[sp][1] for sp in SPLITS]))
    _, b = stats['train']
    print(f'  train image sizes: {collections.Counter(map(tuple, b[:, 2:].astype(int))).most_common(5)} ...')

    yaml = (f'# DUT-Anti-UAV detection (RGB), official train/val/test split. Built by code/prepare_dut_anti_uav.py\n'
            f'# Source: https://github.com/wangdongdut/DUT-Anti-UAV (Google Drive train/val/test zips)\n'
            f'path: {root.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n\nnc: 1\nnames:\n  0: UAV\n')
    for p in (a.yaml, a.yaml_copy):
        Path(p).parent.mkdir(parents=True, exist_ok=True)
        Path(p).write_text(yaml)
        print(f'\nwrote {p}')

    print('\n=== sanity-check images ===')
    draw(root, Path(a.check_dir), a.n, a.seed)


if __name__ == '__main__':
    main()
