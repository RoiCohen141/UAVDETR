"""Training runner for queue_dec11.py (steps 3 and 4). Based on run_uavdetr_dut.py, which is left unchanged
because its backup folder is hard-coded to F:\\seminar\\runs_backup (this runner must never overwrite that folder).

  --repo    which copy of the code to import ultralytics from (UAVDETR or UAVDETR_nwdfix)
  --backup  F: folder that receives last.pt, best.pt, results.csv, timing.csv after every epoch (atomic copy)
  --resume  path to last.pt: continue with the settings saved in the checkpoint (ultralytics resume)
  --nwd-check <md>  wrap wasserstein_loss: on its FIRST call (first batch, before backward/optimizer step) write the
            boxes that reach the loss to <md>; if they are not normalized to 0..1, or constant != --expect-constant,
            stop with exit code 3 (no weight update has happened yet).
Fresh-start settings = runs_backup\\train.log line 34 (only --epochs is a parameter).
"""
import argparse
import csv
import os
import sys
import time
import warnings
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('--repo', required=True)
ap.add_argument('--backup', required=True)
ap.add_argument('--name', default='')
ap.add_argument('--epochs', type=int, default=100)
ap.add_argument('--resume', default='')
ap.add_argument('--nwd-check', default='')
ap.add_argument('--expect-constant', type=float, default=None)
ap.add_argument('--expect-start-epoch', type=int, default=0,
                help='resume only: 1-based epoch the run must start at; otherwise stop with exit 4 before any batch')
ap.add_argument('--check-md', default='', help='resume only: where to write the resume check (epoch, lr, optimizer)')
A = ap.parse_args()

REPO = Path(A.repo)
sys.path.insert(0, str(REPO))
os.chdir(REPO)
os.environ.setdefault('YOLO_CONFIG_DIR', r'D:\seminar_env\yolo-config')
os.environ.setdefault('TORCH_HOME', r'D:\seminar_env\torch-cache')
warnings.filterwarnings('ignore')

import torch  # noqa: E402
import ultralytics  # noqa: E402
from ultralytics import RTDETR  # noqa: E402

assert str(Path(ultralytics.__file__)).lower().startswith(str(REPO).lower()), ultralytics.__file__
print(f'[runner] ultralytics from {ultralytics.__file__}', flush=True)

BACKUP = Path(A.backup)
t0 = {}


class NWDCheckFailed(RuntimeError):
    pass


def install_nwd_check(md_path, expect_constant):
    import ultralytics.models.utils.loss as loss_mod
    orig = loss_mod.wasserstein_loss
    state = {'done': False}

    def wrapped(box1, box2, *args, **kw):
        if not state['done']:
            state['done'] = True
            const = kw.get('constant', orig.__defaults__[-1])
            b1, b2 = box1.detach().float().cpu(), box2.detach().float().cpu()
            ok_range = bool(b1.min() >= -1e-3 and b1.max() <= 1 + 1e-3 and b2.min() >= -1e-3 and b2.max() <= 1 + 1e-3)
            ok_const = expect_constant is None or abs(const - expect_constant) < 1e-9
            lines = [f'# NWD check: first call of wasserstein_loss (first training batch, before backward)', '',
                     f'written {time.strftime("%Y-%m-%d %H:%M:%S")} by queue_dec11_train.py, repo {REPO}', '',
                     f'- constant used in this call: **{const}** (expected {expect_constant}) -> {"OK" if ok_const else "WRONG"}',
                     f'- pred boxes (box1): shape {tuple(b1.shape)}, min {b1.min():.4f}, max {b1.max():.4f}',
                     f'- GT boxes   (box2): shape {tuple(b2.shape)}, min {b2.min():.4f}, max {b2.max():.4f}',
                     f'- format: xywh = (cx, cy, w, h); all values in 0..1 -> {"NORMALIZED" if ok_range else "NOT NORMALIZED"}',
                     '', 'first 5 matched pairs (cx, cy, w, h):', '', '| # | pred | GT | NWD with this constant |', '|---|---|---|---|']
            nwd = orig(box1[:5].detach(), box2[:5].detach(), *args, **kw).flatten().cpu()
            for i in range(min(5, len(b1))):
                p = ', '.join(f'{v:.4f}' for v in b1[i].flatten().tolist())
                g = ', '.join(f'{v:.4f}' for v in b2[i].flatten().tolist())
                lines.append(f'| {i} | {p} | {g} | {nwd[i]:.4f} |')
            g0 = b2[0].flatten().tolist()
            lines += ['', f'GT box 0 in pixels at imgsz 640: w {g0[2] * 640:.1f}, h {g0[3] * 640:.1f} '
                          f'(letterboxed 640x640 input)', '',
                      f'RESULT: {"PASS" if ok_range and ok_const else "FAIL"}']
            txt = '\n'.join(lines) + '\n'
            print(txt, flush=True)
            if not Path(md_path).exists():
                Path(md_path).write_text(txt, encoding='utf-8')
            if not (ok_range and ok_const):
                raise NWDCheckFailed('boxes reaching wasserstein_loss are not normalized or constant is wrong')
        return orig(box1, box2, *args, **kw)

    loss_mod.wasserstein_loss = wrapped
    print('[runner] NWD check installed', flush=True)


def on_train_epoch_start(trainer):
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t0['train'] = time.perf_counter()


def on_train_epoch_end(trainer):
    torch.cuda.synchronize(); t0['train_s'] = time.perf_counter() - t0['train']
    t0['mem'] = torch.cuda.max_memory_reserved() / 2**30; t0['val'] = time.perf_counter()


def on_fit_epoch_end(trainer):
    m = trainer.metrics
    row = dict(epoch=trainer.epoch + 1, train_s=round(t0.get('train_s', float('nan')), 1),
               val_s=round(time.perf_counter() - t0.get('val', time.perf_counter()), 1),
               train_peak_reserved_GiB=round(t0.get('mem', float('nan')), 2),
               mAP50=round(m.get('metrics/mAP50(B)', float('nan')), 4),
               mAP50_95=round(m.get('metrics/mAP50-95(B)', float('nan')), 4))
    print(f'[timing] {row}', flush=True)
    out = Path(trainer.save_dir) / 'timing.csv'
    new = not out.exists()
    with open(out, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def backup(trainer):
    """Atomic copy (tmp + rename) to BACKUP. A failed backup never stops training."""
    try:
        BACKUP.mkdir(parents=True, exist_ok=True)
        for rel in ('weights/last.pt', 'weights/best.pt', 'results.csv', 'timing.csv'):
            src = Path(trainer.save_dir) / rel
            if not src.exists():
                continue
            dst = BACKUP / src.name
            tmp = dst.with_name(dst.name + '.tmp')
            with open(src, 'rb') as fi, open(tmp, 'wb') as fo:
                while chunk := fi.read(1 << 22):
                    fo.write(chunk)
            os.replace(tmp, dst)
        (BACKUP / 'BACKUP_INFO.txt').write_text(
            f'epoch {trainer.epoch + 1} of {trainer.epochs} | run {trainer.save_dir} | {time.strftime("%Y-%m-%d %H:%M:%S")}\n')
        print(f'[backup] epoch {trainer.epoch + 1} -> {BACKUP}', flush=True)
    except Exception as e:
        print(f'[backup] FAILED: {e!r}', flush=True)


CALLBACKS = (('on_train_epoch_start', on_train_epoch_start), ('on_train_epoch_end', on_train_epoch_end),
             ('on_fit_epoch_end', on_fit_epoch_end), ('on_fit_epoch_end', backup), ('on_train_end', backup))


# ------------------------------------------------------------------ resume (fix of 2026-12-12)
def ckpt_expect(path):
    """What the trainer must have after a correct resume: values read straight from the checkpoint file."""
    ck = torch.load(path, map_location='cpu', weights_only=False)
    opt = ck.get('optimizer')
    e = dict(epoch_field=ck.get('epoch'), has_optimizer=opt is not None)
    if opt is not None:
        e['lrs'] = [float(g['lr']) for g in opt['param_groups']]
        k = min(opt['state'])  # first parameter that has optimizer state (index over all groups, in order)
        e['state_index'] = k
        e['step'] = float(opt['state'][k]['step'])
    del ck
    return e


def install_resume_check(expect, expect_start, md_path):
    """On the FIRST on_train_epoch_start (before any batch): epoch, lr and optimizer state must come from the
    checkpoint. If not: write FAIL and exit 4 immediately (no weight update has happened)."""
    state = {'done': False}

    def no_epoch_files(trainer):  # the checkpoint carries save_period=1 -> epoch<N>.pt every epoch; not wanted
        trainer.save_period = -1
        print('[runner] save_period -> -1 (no epoch<N>.pt, only last.pt and best.pt)', flush=True)

    def check(trainer):
        if state['done']:
            return
        state['done'] = True
        params = [p for g in trainer.optimizer.param_groups for p in g['params']]
        live_lrs = [float(g['lr']) for g in trainer.optimizer.param_groups]
        st = trainer.optimizer.state.get(params[expect['state_index']], {}) if expect.get('has_optimizer') else {}
        live_step = float(st['step']) if 'step' in st else None
        start = trainer.epoch + 1
        ok_epoch = start == expect_start and trainer.start_epoch == expect['epoch_field'] + 1
        ok_lr = expect.get('has_optimizer') and len(live_lrs) == len(expect['lrs']) and \
            all(abs(a - b) < 1e-12 for a, b in zip(live_lrs, expect['lrs']))
        ok_opt = live_step is not None and live_step == expect.get('step') and live_step > 0
        ok = bool(ok_epoch and ok_lr and ok_opt)
        L = ['# Step 4: resume check (first epoch, before the first batch)', '',
             f'written {time.strftime("%Y-%m-%d %H:%M:%S")} by queue_dec11_train.py; checkpoint `{A.resume}`', '',
             '| check | checkpoint | trainer now | ok |', '|---|---|---|---|',
             f'| first epoch to run (1-based) | expected {expect_start} (epoch field {expect["epoch_field"]} + 2) '
             f'| {start} | {"OK" if ok_epoch else "WRONG"} |',
             f'| lr per param group | {expect.get("lrs")} | {live_lrs} | {"OK" if ok_lr else "WRONG"} |',
             f'| optimizer state: step count of param #{expect.get("state_index")} | {expect.get("step")} '
             f'| {live_step} | {"OK" if ok_opt else "WRONG"} |',
             f'| optimizer | | {type(trainer.optimizer).__name__} | |',
             f'| best_fitness carried over | | {trainer.best_fitness} | |', '',
             'A fresh start would show epoch 1, step count 0 / no state, and warmup lrs (bias group 0.1).', '',
             f'RESULT: {"PASS" if ok else "FAIL -> stopped before the first batch (exit 4)"}']
        txt = '\n'.join(L) + '\n'
        print(txt, flush=True)
        if md_path:
            Path(md_path).write_text(txt, encoding='utf-8')
        if not ok:
            os._exit(4)

    return (('on_pretrain_routine_start', no_epoch_files), ('on_train_epoch_start', check))


def main():
    if A.nwd_check:
        install_nwd_check(A.nwd_check, A.expect_constant)
    try:
        if A.resume:
            # Fix 2026-12-12: pass the full path. resume=True made check_resume look for the "latest run" instead
            # (model.py lines 334-335 are commented out in this repo), found none and tried torch.load('.').
            resume = str(Path(A.resume).resolve())
            expect = ckpt_expect(resume)
            print(f'[runner] resume from {resume}: {expect}', flush=True)
            model = RTDETR(resume)
            for k, f in CALLBACKS + install_resume_check(expect, A.expect_start_epoch or expect['epoch_field'] + 2,
                                                         A.check_md):
                model.add_callback(k, f)
            model.train(resume=resume)
        else:
            model = RTDETR('ultralytics/cfg/models/UAV-DETR.yaml')
            for k, f in CALLBACKS:
                model.add_callback(k, f)
            # = runs_backup\train.log line 34, except epochs and name
            model.train(data='datasets/dut_anti_uav.yaml', epochs=A.epochs, patience=0, batch=8, imgsz=640,
                        save=True, save_period=1, cache=False, workers=4, project=r'D:\seminar_env\runs\dut',
                        name=A.name, exist_ok=True, pretrained=False, optimizer='AdamW', verbose=True, seed=0,
                        deterministic=True, single_cls=False, rect=False, cos_lr=False, close_mosaic=0,
                        amp=False, fraction=1.0, val=True, plots=True, lr0=0.0001, lrf=1.0, momentum=0.9,
                        weight_decay=0.0001, warmup_epochs=2000, warmup_momentum=0.8, warmup_bias_lr=0.1,
                        nbs=64, hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, translate=0.1, scale=0.5, fliplr=0.5,
                        mosaic=0.0, mixup=0.0)
    except NWDCheckFailed as e:
        print(f'[runner] NWD CHECK FAILED: {e}', flush=True)
        sys.exit(3)
    (BACKUP / 'TRAINING_DONE.txt').write_text(time.strftime('%Y-%m-%d %H:%M:%S') + '\n')


if __name__ == '__main__':
    main()
