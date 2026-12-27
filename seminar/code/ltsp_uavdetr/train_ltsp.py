"""STEP 3: train UAV-DETR from scratch on LTS-P train data. Same settings as the DUT reproduction
(runs_backup/train.log line 34 = code/queue_dec11_train.py); only the data and the stop rule differ.

Stop rule: after every epoch, if the next epoch would end after the time in results/ltsp_uavdetr/HARD_STOP.txt
(ISO time, re-read every epoch), training stops. The learning rate is constant (lrf=1.0), so the number in
epochs=100 has no effect on the schedule; it is only an upper limit.

After every epoch: last.pt (resumable), best.pt, results.csv, timing.csv -> F:\\seminar\\runs_ltsp_backup, and a line in PROGRESS.md.

  python train_ltsp.py                      fresh start
  python train_ltsp.py --resume <last.pt>   continue an interrupted run
"""
import argparse
import csv
import datetime as dt
import os
import sys
import time
import warnings
from pathlib import Path

REPO = Path(r'F:\seminar\code\UAVDETR')
sys.path.insert(0, str(REPO))
os.chdir(REPO)
warnings.filterwarnings('ignore')

import torch  # noqa: E402
import ultralytics  # noqa: E402
from ultralytics import RTDETR  # noqa: E402

assert str(Path(ultralytics.__file__)).lower().startswith(str(REPO).lower()), ultralytics.__file__

RES = Path(r'F:\seminar\results\ltsp_uavdetr')
BACKUP = Path(r'F:\seminar\runs_ltsp_backup')
STOP_FILE = RES / 'HARD_STOP.txt'
t0 = {}


def progress(msg):
    try:
        with open(RES / 'PROGRESS.md', 'a', encoding='utf-8') as f:
            f.write(f'- {dt.datetime.now():%H:%M} {msg}\n')
    except OSError as e:
        print(f'[progress] FAILED {e!r}', flush=True)


def on_train_epoch_start(trainer):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0['epoch'] = time.time()


def on_train_epoch_end(trainer):
    torch.cuda.synchronize()
    t0['train_s'] = time.time() - t0['epoch']
    t0['mem'] = torch.cuda.max_memory_reserved() / 2**30


def copy_atomic(src, dst):
    """tmp + rename, so a reset in the middle of a copy never leaves a broken file on F:."""
    tmp = dst.with_name(dst.name + '.tmp')
    with open(src, 'rb') as fi, open(tmp, 'wb') as fo:
        while chunk := fi.read(1 << 22):
            fo.write(chunk)
    os.replace(tmp, dst)


def backup(trainer, files):
    try:
        BACKUP.mkdir(parents=True, exist_ok=True)
        for rel in files:
            src = Path(trainer.save_dir) / rel
            if src.exists():
                copy_atomic(src, BACKUP / src.name)
        (BACKUP / 'BACKUP_INFO.txt').write_text(f'epoch {trainer.epoch + 1} | {trainer.save_dir} | {dt.datetime.now():%Y-%m-%d %H:%M:%S}\n')
    except Exception as e:  # a failed backup never stops training
        print(f'[backup] FAILED: {e!r}', flush=True)
        progress(f'WARNING backup failed: {e!r}')


def on_fit_epoch_end(trainer):
    now, m = time.time(), trainer.metrics
    row = dict(epoch=trainer.epoch + 1, train_s=round(t0['train_s'], 1), epoch_total_s=round(now - t0['epoch'], 1),
               peak_GiB=round(t0['mem'], 2), mAP50=round(m.get('metrics/mAP50(B)', float('nan')), 4),
               mAP50_95=round(m.get('metrics/mAP50-95(B)', float('nan')), 4), end=f'{dt.datetime.now():%Y-%m-%d %H:%M:%S}')
    out = Path(trainer.save_dir) / 'timing.csv'
    new = not out.exists()
    with open(out, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    backup(trainer, ('weights/last.pt', 'weights/best.pt', 'results.csv', 'timing.csv'))
    per = (time.time() - t0['epoch']) * 1.03  # incl. the copy to F:, 3 % slack
    stop_at = dt.datetime.fromisoformat(STOP_FILE.read_text().strip()).timestamp()
    left = max(0, int((stop_at - time.time()) // per))
    print(f'[timing] {row} | hard stop {dt.datetime.fromtimestamp(stop_at):%H:%M} | full epochs still possible: {left} '
          f'-> planned total {trainer.epoch + 1 + left}', flush=True)
    progress(f'STEP 3 epoch {row["epoch"]} DONE: {row["epoch_total_s"]} s, val mAP50 {row["mAP50"]}, mAP50-95 {row["mAP50_95"]}, '
             f'{row["peak_GiB"]} GiB; planned total {trainer.epoch + 1 + left} epochs; checkpoint on F:')
    if left < 1:
        print('[stop] next epoch would pass the hard stop -> stopping', flush=True)
        trainer.stop = True


def on_train_end(trainer):  # final_eval() has stripped best.pt/last.pt; keep the resumable last.pt on F:
    backup(trainer, ('weights/best.pt', 'results.csv', 'timing.csv'))


CALLBACKS = (('on_train_epoch_start', on_train_epoch_start), ('on_train_epoch_end', on_train_epoch_end),
             ('on_fit_epoch_end', on_fit_epoch_end), ('on_train_end', on_train_end))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--resume', default='')
    a = ap.parse_args()
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    torch.cuda.set_per_process_memory_fraction(min(1.0, 15 / total), 0)  # OOM error instead of silent, slow RAM spill
    if a.resume:
        model = RTDETR(a.resume)
        for k, f in CALLBACKS:
            model.add_callback(k, f)
        model.train(resume=a.resume)
    else:
        model = RTDETR('ultralytics/cfg/models/UAV-DETR.yaml')  # random init, no weights loaded
        for k, f in CALLBACKS:
            model.add_callback(k, f)
        model.train(data=r'D:\seminar_env\datasets\LTSP_det\ltsp_det.yaml', epochs=100, patience=0, batch=8, imgsz=640,
                    save=True, save_period=-1, cache=False, workers=4, project=r'D:\seminar_env\runs\ltsp_uavdetr',
                    name='uavdetr_ltsp', exist_ok=True, pretrained=False, optimizer='AdamW', verbose=True, seed=0,
                    deterministic=True, single_cls=False, rect=False, cos_lr=False, close_mosaic=0,
                    amp=False, fraction=1.0, val=True, plots=True, lr0=0.0001, lrf=1.0, momentum=0.9,
                    weight_decay=0.0001, warmup_epochs=2000, warmup_momentum=0.8, warmup_bias_lr=0.1,
                    nbs=64, hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, translate=0.1, scale=0.5, fliplr=0.5,
                    mosaic=0.0, mixup=0.0)
    (BACKUP / 'TRAINING_DONE.txt').write_text(f'{dt.datetime.now():%Y-%m-%d %H:%M:%S}\n')
    progress('STEP 3 TRAINING DONE (hard-stop rule), best.pt on F:\\seminar\\runs_ltsp_backup')


if __name__ == '__main__':
    main()
