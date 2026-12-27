"""Train UAV-DETR on DUT-Anti-UAV with the repo's own ultralytics, without editing train.py or model code.

Settings follow the paper where it states them (from scratch, 100 epochs for the full run) and the repo's
train.py / default.yaml otherwise (imgsz 640, AdamW lr0 1e-4, no mosaic, AMP off).
Records per-epoch wall time and peak GPU memory in <project>/<name>/timing.csv.

  D:\\seminar_env\\envs\\uavdetr\\python.exe F:\\seminar\\code\\run_uavdetr_dut.py --epochs 2 --batch 16 --name uavdetr_e2
"""
import argparse
import csv
import os
import sys
import time
import warnings
from pathlib import Path

REPO = Path(r'F:\seminar\code\UAVDETR')
sys.path.insert(0, str(REPO))
os.chdir(REPO)  # relative cfg/data paths as in train.py
os.environ.setdefault('YOLO_CONFIG_DIR', r'D:\seminar_env\yolo-config')
os.environ.setdefault('TORCH_HOME', r'D:\seminar_env\torch-cache')
warnings.filterwarnings('ignore')

import torch  # noqa: E402
import ultralytics  # noqa: E402
from ultralytics import RTDETR  # noqa: E402

assert Path(ultralytics.__file__).is_relative_to(REPO), ultralytics.__file__  # no resolve(): F: is a network share

rows, t0 = [], {}


def on_train_epoch_start(trainer):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0['train'] = time.perf_counter()


def on_train_epoch_end(trainer):
    torch.cuda.synchronize()
    t0['train_s'] = time.perf_counter() - t0['train']
    t0['train_mem'] = torch.cuda.max_memory_reserved() / 2**30
    t0['val'] = time.perf_counter()


def on_fit_epoch_end(trainer):  # after validation
    m = trainer.metrics
    row = dict(epoch=trainer.epoch + 1, train_s=round(t0['train_s'], 1),
               val_s=round(time.perf_counter() - t0['val'], 1),
               train_peak_reserved_GiB=round(t0['train_mem'], 2),
               mAP50=round(m.get('metrics/mAP50(B)', float('nan')), 4),
               mAP50_95=round(m.get('metrics/mAP50-95(B)', float('nan')), 4))
    rows.append(row)
    print(f'[timing] {row}', flush=True)
    out = Path(trainer.save_dir) / 'timing.csv'  # appended every epoch, so progress can be read while training
    new = not out.exists()
    with open(out, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


BACKUP = Path(r'F:\seminar\runs_backup')  # D: is wiped when the lab desktop resets -> keep resumable copy on F:
BACKUP_FILES = ('weights/last.pt', 'weights/best.pt', 'results.csv', 'timing.csv', '../train.log')


def backup_to_f(trainer):
    """Copy last.pt, best.pt, results.csv, timing.csv, train.log to F:\\seminar\\runs_backup (flat, overwritten).
    Runs after save_metrics() + save_model() of each epoch. Copy to *.tmp first, then rename, so a reset
    in the middle of a copy never leaves a broken last.pt on F:. A failed backup never stops training."""
    try:
        BACKUP.mkdir(parents=True, exist_ok=True)
        for rel in BACKUP_FILES:
            src = (Path(trainer.save_dir) / rel)
            if not src.exists():
                continue
            dst = BACKUP / src.name
            tmp = dst.with_name(dst.name + '.tmp')
            with open(src, 'rb') as fi, open(tmp, 'wb') as fo:  # plain read: works while cmd appends to train.log
                while chunk := fi.read(1 << 22):
                    fo.write(chunk)
            os.replace(tmp, dst)
        (BACKUP / 'BACKUP_INFO.txt').write_text(
            f'epoch {trainer.epoch + 1} of {trainer.epochs} | run {trainer.save_dir} | {time.strftime("%Y-%m-%d %H:%M:%S")}\n')
        print(f'[backup] epoch {trainer.epoch + 1} -> {BACKUP}', flush=True)
    except Exception as e:  # e.g. F: full or share offline
        print(f'[backup] FAILED: {e!r}', flush=True)


CALLBACKS = (('on_train_epoch_start', on_train_epoch_start), ('on_train_epoch_end', on_train_epoch_end),
             ('on_fit_epoch_end', on_fit_epoch_end), ('on_fit_epoch_end', backup_to_f),
             ('on_train_end', backup_to_f))


def main():
    # Guard is required on Windows: DataLoader workers re-import this file (spawn); without it they hang.
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg', default='ultralytics/cfg/models/UAV-DETR.yaml')
    ap.add_argument('--data', default='datasets/dut_anti_uav.yaml')
    ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--fraction', type=float, default=1.0)  # <1 only for the batch-size probe
    ap.add_argument('--no-val', action='store_true')
    ap.add_argument('--project', default=r'D:\seminar_env\runs\dut')
    ap.add_argument('--name', default='uavdetr')
    ap.add_argument('--save-period', type=int, default=-1)  # 1 = keep a checkpoint of every epoch (last.pt is always saved)
    ap.add_argument('--resume', default='')  # path to last.pt: continue an interrupted run with its saved settings
    ap.add_argument('--mem-cap-gib', type=float, default=0)  # cap PyTorch GPU memory: OOM error instead of silent
    #   Windows sysmem fallback (spilling to RAM made batch 16 ~20x slower on the 16 GB A4000)
    a = ap.parse_args()

    if a.mem_cap_gib:
        total = torch.cuda.get_device_properties(0).total_memory / 2**30
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_cap_gib / total), 0)
        print(f'GPU memory cap: {a.mem_cap_gib} of {total:.1f} GiB', flush=True)

    if a.resume:  # all training settings come from the checkpoint's saved args
        model = RTDETR(a.resume)
        for k, f in CALLBACKS:
            model.add_callback(k, f)
        model.train(resume=True)
        return

    model = RTDETR(a.cfg)  # from scratch: no model.load(...), as in train.py and the paper
    for k, f in CALLBACKS:
        model.add_callback(k, f)

    model.train(data=a.data, epochs=a.epochs, batch=a.batch, imgsz=a.imgsz, workers=a.workers, seed=a.seed,
                fraction=a.fraction, val=not a.no_val, cache=False, patience=0, pretrained=False, amp=False,
                project=a.project, name=a.name, exist_ok=True, plots=not a.no_val, save_period=a.save_period)


if __name__ == '__main__':
    main()
