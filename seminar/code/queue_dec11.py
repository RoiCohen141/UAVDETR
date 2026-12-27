"""queue_dec11.py -- unattended GPU queue of 2026-12-11. Start it with F:\\seminar\\RESUME_QUEUE.bat (detached).

Order (one GPU job at a time):
  prep  DUT-Anti-UAV from Google Drive (needed by 1, 3, 4) ; LTS-P Test from Zenodo in a background thread (needed by 2)
  1     UAV-DETR runs_backup\\best.pt on DUT split=test, imgsz 640          -> results\\dut_test_eval.md
  2     baseline pipeline + ReID (held-out check if train data exists, then 98 test seqs) -> submissions\\reid_yolov12.zip,
        results\\exp_reid.md
  3     fix C: copy of the code with wasserstein_loss(constant=0.02), fresh 30 epochs -> runs_backup_nwdfix\\,
        results\\exp_nwd_fix.md
  4     resume the original run to epoch 100: runs_backup\\last.pt (epoch 67) is copied once to runs_backup_resume\\last.pt,
        and every (re)start resumes from runs_backup_resume\\last.pt (backed up after every epoch, survives a reset of D:)
        -> runs_backup_resume\\, results\\repro_resume_check.md, results\\repro_final.md
  5     ReID vs no ReID on 2 held-out TRAIN sequences (GPU, after step 4)      -> results\\reid_heldout\\RESULTS.md
  CPU   GT-as-detections experiment in a parallel thread (only if LTS-P train data is on disk) -> results\\gt_as_dets\\
  2026-12-12 fixes: step 4 passes the full checkpoint path (resume=True failed: torch.load('.')), no epoch<N>.pt.
Every step skips itself when its output file exists and resumes from its last checkpoint / finished sequence.
After every step one line is appended to results\\queue_status.md. Nothing existing on F: is deleted or overwritten.
"""
import csv
import ctypes
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
import zipfile
from pathlib import Path

F = Path(r'F:\seminar')
RES = F / 'results'
LOGS = RES / 'queue_logs'
STATUS = RES / 'queue_status.md'
CODE = F / 'code'
SUBS = F / 'submissions'
PY_UAV = r'D:\seminar_env\envs\uavdetr\python.exe'
PY_BOT = r'D:\seminar_env\envs\yolov12_botsort\python.exe'
DS = Path(r'D:\seminar_env\datasets')
DUT = DS / 'DUT-Anti-UAV'
LTSP = DS / 'LTS-P'
RUNS = Path(r'D:\seminar_env\runs')
BOT_SRC = CODE / 'YOLOv12-BoT-SORT-ReID' / 'BoT-SORT'
BOT = Path(r'D:\seminar_env\work\BoT-SORT')  # working copy: predict_track3.py re-copies the ReID weights into
#                                               logs/sbs_S50 at every start; on a copy nothing in F:\seminar\code changes
DUT_IDS = {'train': '1RVsSGPUKTdmoyoPTBTWwroyulLek1eTj', 'val': '1333uEQfGuqTKslRkkeLSCxylh6AQ0X6n',
           'test': '1L1zeW1EMDLlXHClSDcCjl3rs_A6sVai0'}
DUT_N = {'train': 5200, 'val': 2600, 'test': 2200}
HELD19 = sorted(json.loads((SUBS / 'partial' / 'trackeval' / 'baseline_heldout.json').read_text())['per_seq'])
TRAIN_ZIP_BYTES = 3765271994  # Zenodo 15853476 Train.zip (download_ltsp.ps1)

ENV = dict(os.environ, PYTHONNOUSERSITE='1', PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1',
           HF_HOME=r'D:\seminar_env\hf-cache', TORCH_HOME=r'D:\seminar_env\torch-cache',
           YOLO_CONFIG_DIR=r'D:\seminar_env\yolo-config', TEMP=r'D:\seminar_env\tmp', TMP=r'D:\seminar_env\tmp')
_lock = threading.Lock()


def now():
    return f'{datetime.datetime.now():%Y-%m-%d %H:%M:%S}'


def log(msg):
    print(f'[{now()}] {msg}', flush=True)


def status(step, state, output='', error=''):
    """Append one row to queue_status.md (append-only, so RESUME_QUEUE.bat can add lines too)."""
    with _lock:
        if not STATUS.exists():
            STATUS.write_text('# queue_dec11 status (append-only; newest row at the bottom)\n\n'
                              '| time | step | state | output | error / note |\n|---|---|---|---|---|\n', encoding='utf-8')
        clean = lambda s: str(s).replace('|', '/').replace('\n', ' ')[:600]  # noqa: E731
        with open(STATUS, 'a', encoding='utf-8') as f:
            f.write(f'| {now()} | {step} | {state} | {clean(output)} | {clean(error)} |\n')
    log(f'STATUS {step}: {state} {output} {error}')


def run(cmd, logname, cwd=None, log_path=None, env=None):
    lf = Path(log_path) if log_path else LOGS / f'{logname}.log'
    lf.parent.mkdir(parents=True, exist_ok=True)
    log(f'RUN {logname}: {" ".join(map(str, cmd))}  (log {lf})')
    t = time.time()
    with open(lf, 'a', encoding='utf-8', errors='replace') as f:
        f.write(f'\n===== {now()} {" ".join(map(str, cmd))}\n')
        f.flush()
        rc = subprocess.run([str(c) for c in cmd], cwd=cwd, env=env or ENV, stdout=f,
                            stderr=subprocess.STDOUT).returncode
    log(f'  -> exit {rc} after {time.time() - t:.0f}s')
    return rc


def free_gb(p='F:\\'):
    """Free bytes available to THIS user (respects the 5 GB quota of the F: share; shutil.disk_usage reports the
    server's whole free space, 1.4 TB, which is wrong here)."""
    avail = ctypes.c_ulonglong(0)
    ctypes.windll.kernel32.GetDiskFreeSpaceExW(ctypes.c_wchar_p(p), ctypes.byref(avail), None, None)
    return avail.value / 1e9


def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        while b := f.read(1 << 22):
            h.update(b)
    return h.hexdigest()


def copy_atomic(src, dst):
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + '.tmp')
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def read_results_csv(p):
    if not Path(p).exists():
        return []
    with open(p, newline='') as f:
        rows = list(csv.reader(f))
    if not rows:
        return []
    head = [h.strip() for h in rows[0]]
    return [dict(zip(head, (v.strip() for v in r))) for r in rows[1:] if r]


def last_epoch(p):
    r = read_results_csv(p)
    return int(float(r[-1]['epoch'])) if r else 0


# ------------------------------------------------------------------ prep
def prep_dut():
    if all(len(list((DUT / 'labels' / s).glob('*.txt'))) == n for s, n in DUT_N.items()) \
            and all(len(list((DUT / 'images' / s).glob('*.jpg'))) == n for s, n in DUT_N.items()):
        log('DUT-Anti-UAV already prepared')
        return True
    status('prep DUT', 'started', str(DUT), 'download 1.39 GB from Google Drive (SETUP_NOTES.md)')
    raw = DUT / 'raw'
    raw.mkdir(parents=True, exist_ok=True)
    for split, fid in DUT_IDS.items():
        z = raw / f'{split}.zip'
        for attempt in range(3):
            if z.exists() and zipfile.is_zipfile(z):
                break
            if z.exists():
                z.rename(z.with_suffix(f'.bad{int(time.time())}'))
            run([PY_UAV, '-m', 'gdown', fid, '-O', z], 'prep_dut_download')
        if not (z.exists() and zipfile.is_zipfile(z)):
            status('prep DUT', 'FAILED', str(z), 'Google Drive download failed 3x (see queue_logs/prep_dut_download.log)')
            return False
    rc = run([PY_UAV, '-I', CODE / 'prepare_dut_anti_uav.py', '--yaml-copy', DS / 'dut_anti_uav_copy_dec11.yaml',
              '--check-dir', RUNS / 'dut_check_dec11'], 'prep_dut_prepare')  # --yaml-copy/--check-dir: keep F: unchanged
    ok = rc == 0 and all(len(list((DUT / 'images' / s).glob('*.jpg'))) == n for s, n in DUT_N.items())
    status('prep DUT', 'done' if ok else 'FAILED', str(DUT), '' if ok else f'prepare exit {rc}')
    return ok


LTSP_STATE = {}


def prep_ltsp_test():
    try:
        _prep_ltsp_test()
    except Exception:
        status('prep LTS-P test', 'ERROR', '', traceback.format_exc()[-500:])
    LTSP_STATE.setdefault('test', False)  # step 2 waits on this key


def _prep_ltsp_test():
    ti = LTSP / 'test' / 'TestImages'
    if ti.exists() and len([p for p in ti.iterdir() if p.is_dir()]) == 98 and (LTSP / 'test' / '.bb2p_02_fixed').exists():
        LTSP_STATE['test'] = True
        return
    status('prep LTS-P test', 'started', str(LTSP), 'Zenodo Test.zip 3.77 GB + BB2P_02 fix (download_ltsp.ps1 -OnlyTest)')
    rc = run(['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', CODE / 'ltsp' / 'download_ltsp.ps1',
              '-OnlyTest'], 'prep_ltsp_test')
    ok = rc == 0 and ti.exists() and len([p for p in ti.iterdir() if p.is_dir()]) == 98
    LTSP_STATE['test'] = ok
    status('prep LTS-P test', 'done' if ok else 'FAILED', str(ti), '' if ok else f'exit {rc}, see queue_logs/prep_ltsp_test.log')


def train_available():
    return (LTSP / 'train' / 'TrainImages').is_dir() and (LTSP / 'train' / 'TrainLabels').is_dir()


# ------------------------------------------------------------------ step 1
def write_eval_md(md, title, js, logf, extra=''):
    r = json.loads(Path(js).read_text())
    full = Path(logf).read_text(encoding='utf-8', errors='replace')
    Path(md).write_text(
        f'# {title}\n\nWritten {now()} by code/queue_dec11.py. Numbers from `{js}` (written by '
        f'code/queue_dec11_dut_eval.py), full output below.\n\n{extra}'
        f'| weights | split | imgsz | P | R | mAP50 | mAP50-95 |\n|---|---|---|---|---|---|---|\n'
        f"| `{r['weights']}` (epoch field {r['ckpt_epoch_field']}) | {r['split']} | {r['imgsz']} | {r['P']:.5f} | "
        f"{r['R']:.5f} | {r['mAP50']:.5f} | {r['mAP50_95']:.5f} |\n\n"
        f'## Full output\n\n```\n{full}\n```\n', encoding='utf-8')


def step1():
    md = RES / 'dut_test_eval.md'
    if md.exists():
        return status('1 DUT test', 'skipped (output exists)', md)
    status('1 DUT test', 'started', md, 'ETA ~5-10 min')
    js, lf = LOGS / 'dut_test_eval.json', LOGS / 'dut_test_eval.log'
    rc = run([PY_UAV, CODE / 'queue_dec11_dut_eval.py', '--weights', F / 'runs_backup' / 'best.pt', '--split', 'test',
              '--imgsz', '640', '--name', 'test_runs_backup_best', '--out-json', js], 'dut_test_eval', log_path=lf)
    if rc != 0 or not js.exists():
        return status('1 DUT test', 'FAILED', lf, f'exit {rc}')
    write_eval_md(md, 'UAV-DETR runs_backup\\best.pt on DUT-Anti-UAV test (2200 images)', js, lf,
                  'Checkpoint: the original run, backed up at epoch 67 of 100 (val mAP50-95 0.61182 in results.csv).\n\n')
    status('1 DUT test', 'done', md)


# ------------------------------------------------------------------ step 2
def bot_copy():
    if not (BOT / 'tools' / 'predict_track3.py').exists():
        subprocess.run(['robocopy', str(BOT_SRC), str(BOT), '/E', '/NFL', '/NDL', '/NJH', '/NJS', '/XD', 'runs', 'submit',
                        '__pycache__'], capture_output=True)
    return (BOT / 'tools' / 'predict_track3.py').exists()


def make_view(name, frames_root, first_dir, seqs):
    view = LTSP / 'views' / name
    if view.exists():
        subprocess.run(['cmd', '/c', 'rmdir', '/s', '/q', str(view)], capture_output=True)  # junctions only
    (view / 'Test_imgs').mkdir(parents=True)
    for s in seqs:
        subprocess.run(['cmd', '/c', 'mklink', '/J', str(view / 'Test_imgs' / s), str(Path(frames_root) / s)],
                       capture_output=True, check=True)
    subprocess.run(['cmd', '/c', 'mklink', '/J', str(view / 'TestLabels_FirstFrameOnly'), str(first_dir)],
                   capture_output=True, check=True)
    return str(view).replace('\\', '/') + '/'


def done_seqs(out, seqs):
    """Sequences with a complete txt. A non-empty file whose last byte is not a newline was cut by a crash:
    it is moved to <out>/_suspect/ (our own output) and redone."""
    ok = []
    for s in seqs:
        p = Path(out) / f'{s}.txt'
        if not p.exists():
            continue
        if p.stat().st_size and open(p, 'rb').read()[-1:] != b'\n':
            sus = Path(out) / '_suspect'
            sus.mkdir(exist_ok=True)
            os.replace(p, sus / f'{s}_{int(time.time())}.txt')
            continue
        ok.append(s)
    return ok


def predict(view_src, out, logname, reid):
    cmd = [PY_BOT, 'tools/predict_track3.py', '--weights', './yolov12/weights/ViA_yolov12n.pt', '--source', view_src,
           '--img-size', '1600', '--device', '0', '--track_buffer', '60', '--agnostic-nms', '--hide-labels-name',
           '--nosave', '--project', RUNS / 'ltsp' / f'{logname}_img', '--save_path_answer', out]
    if reid:  # as in run_track3_demo.ps1 (the track3 demo with ReID)
        cmd += ['--with-reid', '--fast-reid-config', 'logs/sbs_S50/config.yaml',
                '--fast-reid-weights', 'logs/sbs_S50/model_0016.pth']
    return run(cmd, logname, cwd=BOT)


def heldout_compare():
    """2 held-out TRAIN sequences, with and without ReID, scored with TrackEval. Returns (state, dict)."""
    js = RES / 'reid_heldout' / 'compare.json'
    if js.exists():
        return 'done', json.loads(js.read_text())
    if not train_available():
        return 'not run', {'reason': 'LTS-P train data (needed for GT) is not on this machine; '
                                     f'Train.zip = {TRAIN_ZIP_BYTES:,} B, not downloaded without approval'}
    seqs = HELD19[:2]
    img_root, lab_root = LTSP / 'train' / 'TrainImages', LTSP / 'train' / 'TrainLabels'
    w = RUNS / 'reid_heldout'
    ff, gt = w / 'first_frame', w / 'mot_gt'
    ff.mkdir(parents=True, exist_ok=True)
    for s in seqs:
        lines = [l.strip() for l in (lab_root / f'{s}.txt').read_text().splitlines() if l.strip()]
        (ff / f'{s}.txt').write_text(''.join(l + '\n' for l in lines if l.split(',')[0] == '1'))
        (gt / s / 'gt').mkdir(parents=True, exist_ok=True)
        (gt / s / 'gt' / 'gt.txt').write_text(''.join(l + '\n' for l in lines))
        n = len(list((img_root / s).glob('*.jpg')))
        (gt / s / 'seqinfo.ini').write_text(f'[Sequence]\nname={s}\nimDir=img1\nframeRate=30\nseqLength={n}\n'
                                             'imWidth=640\nimHeight=512\nimExt=.jpg\n')
    (w / 'seqmap.txt').write_text('name\n' + ''.join(f'{s}\n' for s in seqs))
    res = {'seqs': seqs}
    for tag, reid in (('noreid', False), ('reid', True)):
        out = RES / 'reid_heldout' / tag
        out.mkdir(parents=True, exist_ok=True)
        todo = [s for s in seqs if s not in done_seqs(out, seqs)]
        if todo:
            rc = predict(make_view(f'reid_heldout_{tag}', img_root, ff, todo), out, f'reid_heldout_{tag}', reid)
            if rc != 0 and tag == 'reid':
                return 'FAILED', {'reason': f'ReID run exit {rc}, see queue_logs/reid_heldout_reid.log'}
        tf = w / 'trackeval' / tag
        (tf / tag / 'data').mkdir(parents=True, exist_ok=True)
        for s in seqs:
            (tf / tag / 'data' / f'{s}.txt').write_bytes((out / f'{s}.txt').read_bytes())
        j = RES / 'reid_heldout' / f'trackeval_{tag}.json'
        run([PY_BOT, CODE / 'ltsp' / 'eval_trackeval.py', '--gt-folder', gt, '--trackers-folder', tf, '--tracker', tag,
             '--seqmap', w / 'seqmap.txt', '--out-json', j], f'reid_heldout_eval_{tag}')
        res[tag] = json.loads(j.read_text())
    js.write_text(json.dumps(res, indent=1))
    return 'done', res


def step2():
    md = RES / 'exp_reid.md'
    if md.exists():
        return status('2 ReID', 'skipped (output exists)', md)
    if not bot_copy():
        return status('2 ReID', 'FAILED', BOT, 'could not copy BoT-SORT to D:')
    status('2 ReID', 'started', md, 'ETA ~2-4 h (98 seqs, 74,537 frames, ReID per box)')
    t_start = time.time()
    hstate, hres = heldout_compare()
    status('2a ReID held-out', hstate, RES / 'reid_heldout', hres.get('reason', ''))
    if hstate == 'FAILED':
        md.write_text(f'# Step 2 ReID: FAILED on the held-out check\n\n{hres["reason"]}\n\nStep skipped, queue went on.\n',
                      encoding='utf-8')
        return status('2 ReID', 'FAILED -> skipped', md, hres['reason'])

    while not LTSP_STATE:  # LTS-P test download thread
        time.sleep(30)
    if not LTSP_STATE.get('test'):
        return status('2 ReID', 'FAILED', '', 'LTS-P test data not available (download failed)')
    seqs = sorted(p.name for p in (LTSP / 'test' / 'TestImages').iterdir() if p.is_dir())
    out = SUBS / 'partial' / 'reid_yolov12' / 'test'
    out.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, 4):
        todo = [s for s in seqs if s not in done_seqs(out, seqs)]
        if not todo:
            break
        status('2b ReID test', f'running attempt {attempt}', out, f'{len(todo)} of 98 sequences to do')
        rc = predict(make_view('reid_test_todo', LTSP / 'test' / 'TestImages', LTSP / 'test' / 'TestLabels_FirstFrameOnly',
                               todo), out, 'reid_test', True)
        if rc != 0 and not done_seqs(out, seqs):
            md.write_text(f'# Step 2 ReID: FAILED\n\nThe ReID run exited with {rc} before finishing any sequence. '
                          'See results/queue_logs/reid_test.log. Step skipped.\n', encoding='utf-8')
            return status('2 ReID', 'FAILED -> skipped', md, f'exit {rc}, no sequence finished')
    left = [s for s in seqs if s not in done_seqs(out, seqs)]
    if left:
        return status('2 ReID', 'INCOMPLETE', out, f'{len(left)} sequences missing after 3 attempts: {left[:5]}')
    z = SUBS / 'reid_yolov12.zip'
    if not z.exists():
        run([PY_UAV, CODE / 'ltsp' / 'check_submission.py', '--dir', out, '--frames-root', LTSP / 'test' / 'TestImages',
             '--first-frame-dir', LTSP / 'test' / 'TestLabels_FirstFrameOnly', '--zip', z], 'zip_reid_yolov12')
    if not z.exists():
        return status('2 ReID', 'FAILED', z, 'check_submission.py did not build the zip, see queue_logs/zip_reid_yolov12.log')
    write_reid_md(md, out, z, hstate, hres, time.time() - t_start)
    status('2 ReID', 'done', f'{md} ; {z}', 'NOT uploaded')


def txt_stats(d, seqs):
    rows = ids = 0
    for s in seqs:
        lines = [l for l in (Path(d) / f'{s}.txt').read_text().splitlines() if l.strip()]
        rows += len(lines)
        ids += len({l.split(',')[1] for l in lines})
    return rows, ids


def write_reid_md(md, out, z, hstate, hres, secs):
    seqs = sorted(p.stem for p in Path(out).glob('*.txt'))
    base = SUBS / 'partial' / 'baseline_yolov12' / 'test'
    r_rows, r_ids = txt_stats(out, seqs)
    b_rows, b_ids = txt_stats(base, seqs) if all((base / f'{s}.txt').exists() for s in seqs) else (None, None)
    with zipfile.ZipFile(z) as zz:
        names = sorted(zz.namelist())
    with zipfile.ZipFile(SUBS / 'baseline_yolov12.zip') as zz:
        bnames = sorted(zz.namelist())
    L = ['# Step 2: baseline pipeline + ReID', '', f'Written {now()} by code/queue_dec11.py. Run time {secs / 3600:.2f} h.', '',
         '## What changed', '',
         'Same command as baseline_yolov12.zip (submissions/partial/pipeline.log): ViA_yolov12n.pt, BoT-SORT, '
         '--img-size 1600, --track_buffer 60, --agnostic-nms, all other options default. **One change:** '
         '`--with-reid --fast-reid-config logs/sbs_S50/config.yaml --fast-reid-weights logs/sbs_S50/model_0016.pth` '
         '(the base repo\'s ReID weights, as in the track3 demo, run_track3_demo.ps1). Run from a copy of BoT-SORT on D: '
         '(predict_track3.py re-downloads the ReID files into logs/sbs_S50 at start).', '',
         '## Held-out check (2 TRAIN sequences, TrackEval)', '']
    if hstate == 'done':
        L += [f"Sequences: {', '.join(hres['seqs'])}. JSON: results/reid_heldout/trackeval_{{noreid,reid}}.json", '',
              '| run | HOTA | DetA | AssA | IDSW |', '|---|---|---|---|---|']
        for tag in ('noreid', 'reid'):
            c = hres[tag]['combined']
            L.append(f"| {tag} | {c['HOTA']:.4f} | {c['DetA']:.4f} | {c['AssA']:.4f} | {c['IDSW']} |")
    else:
        L.append(f'**Not run.** {hres.get("reason", "")}')
    L += ['', '## Test set (98 sequences)', '',
          f'- output txt: `{out}` ({len(seqs)} files), zip: `{z}` ({Path(z).stat().st_size:,} B, md5 {md5(z)}). **Not uploaded.**',
          f'- zip layout = baseline_yolov12.zip layout: {names == bnames} ({len(names)} vs {len(bnames)} entries, same names)',
          f'- rows: ReID {r_rows:,} vs baseline {b_rows:,}' if b_rows else f'- rows: ReID {r_rows:,}',
          f'- distinct track ids summed over sequences: ReID {r_ids:,} vs baseline {b_ids:,} '
          '(descriptive only: not ID switches; HOTA/DetA/AssA/IDSW on test exist only on Codabench after an upload)'
          if b_ids else f'- distinct track ids summed over sequences: {r_ids:,}', '',
          'Prediction (results/PREDICTIONS_2026-12-11.md) can only be checked against Codabench after the student uploads the zip.']
    md.write_text('\n'.join(L) + '\n', encoding='utf-8')


# ------------------------------------------------------------------ step 3
NWD_REPO = CODE / 'UAVDETR_nwdfix'
NWD_BACKUP = F / 'runs_backup_nwdfix'
NWD_RUN = RUNS / 'dut' / 'uavdetr_nwdfix_e30'
OLD_CALL = 'nwd = wasserstein_loss(pred_bboxes, gt_bboxes)'
NEW_CALL = 'nwd = wasserstein_loss(pred_bboxes, gt_bboxes, constant=0.02)  # queue_dec11 fix C (was the default 12.8)'


def make_nwd_repo():
    if not NWD_REPO.exists():
        tmp = CODE / 'UAVDETR_nwdfix.tmp'
        if tmp.exists():
            shutil.rmtree(tmp)  # our own half-finished copy
        shutil.copytree(CODE / 'UAVDETR', tmp, ignore=shutil.ignore_patterns('__pycache__', 'runs', '*.pt'))
        lp = tmp / 'ultralytics' / 'models' / 'utils' / 'loss.py'
        src = lp.read_text(encoding='utf-8')
        assert src.count(OLD_CALL) == 1, 'expected exactly one wasserstein_loss call in loss.py'
        lp.write_text(src.replace(OLD_CALL, NEW_CALL), encoding='utf-8')
        os.replace(tmp, NWD_REPO)
    src = (NWD_REPO / 'ultralytics' / 'models' / 'utils' / 'loss.py').read_text(encoding='utf-8')
    return NEW_CALL in src


def prepare_resume_dir(run_dir, sources):
    """Copy the newest backup into the D: run dir when D: was wiped (never touches the F: sources)."""
    w = Path(run_dir) / 'weights'
    for name, dst in (('last.pt', w / 'last.pt'), ('best.pt', w / 'best.pt'),
                      ('results.csv', Path(run_dir) / 'results.csv'), ('timing.csv', Path(run_dir) / 'timing.csv')):
        if dst.exists():
            continue
        for s in sources:
            if (Path(s) / name).exists():
                copy_atomic(Path(s) / name, dst)
                break
    return w / 'last.pt'


def ckpt_info(p, repo):
    snip = ('import sys, json, torch; sys.path.insert(0, sys.argv[2]); ck = torch.load(sys.argv[1], map_location="cpu", '
            'weights_only=False); a = ck.get("train_args") or {}; print("CKPT " + json.dumps(dict(epoch=ck.get("epoch"), '
            'has_optimizer=ck.get("optimizer") is not None, epochs=a.get("epochs"), save_dir=str(a.get("save_dir")), '
            'data=a.get("data"))))')
    r = subprocess.run([PY_UAV, '-c', snip, str(p), str(repo)], cwd=repo, env=ENV, capture_output=True, text=True)
    for line in r.stdout.splitlines():
        if line.startswith('CKPT '):
            return json.loads(line[5:])
    return {'error': (r.stderr or r.stdout)[-800:]}


def step3():
    md = RES / 'exp_nwd_fix.md'
    if md.exists():
        return status('3 NWD fix', 'skipped (output exists)', md)
    if not make_nwd_repo():
        return status('3 NWD fix', 'FAILED', NWD_REPO, 'could not make the code copy with constant=0.02')
    check = RES / 'nwd_fix_batch0_check.md'
    if check.exists() and 'RESULT: FAIL' in check.read_text(encoding='utf-8'):
        return status('3 NWD fix', 'skipped (NWD check failed earlier)', check)
    status('3 NWD fix', 'started', NWD_BACKUP, f'ETA ~6.1 h (30 x ~12.2 min); F: free {free_gb():.1f} GB')
    NWD_BACKUP.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, 4):
        if last_epoch(NWD_BACKUP / 'results.csv') >= 30:
            break
        cmd = [PY_UAV, CODE / 'queue_dec11_train.py', '--repo', NWD_REPO, '--backup', NWD_BACKUP, '--name', NWD_RUN.name,
               '--epochs', '30', '--nwd-check', check, '--expect-constant', '0.02']
        if (NWD_BACKUP / 'last.pt').exists() or (NWD_RUN / 'weights' / 'last.pt').exists():
            cmd += ['--resume', prepare_resume_dir(NWD_RUN, [NWD_BACKUP])]
        status('3 NWD fix', f'training attempt {attempt}', NWD_BACKUP,
               f'resume from epoch {last_epoch(NWD_BACKUP / "results.csv")}' if '--resume' in cmd else 'fresh start')
        rc = run(cmd, 'train_nwdfix', log_path=NWD_BACKUP / 'train.log')
        if rc == 3 or (check.exists() and 'RESULT: FAIL' in check.read_text(encoding='utf-8')):
            md.write_text('# Step 3 fix C: NOT trained\n\nThe boxes reaching wasserstein_loss were not normalized (or the '
                          f'constant was not 0.02). Details: `{check}`. Step skipped, queue went on to step 4.\n',
                          encoding='utf-8')
            return status('3 NWD fix', 'NWD check FAILED -> skipped', check)
    if last_epoch(NWD_BACKUP / 'results.csv') < 30:
        return status('3 NWD fix', 'INCOMPLETE', NWD_BACKUP, f'stopped at epoch {last_epoch(NWD_BACKUP / "results.csv")}')
    write_nwd_md(md, check)
    status('3 NWD fix', 'done', md)


def write_nwd_md(md, check):
    new = {int(float(r['epoch'])): r for r in read_results_csv(NWD_BACKUP / 'results.csv')}
    old = {int(float(r['epoch'])): r for r in read_results_csv(F / 'runs_backup' / 'results.csv')}
    R, M = 'metrics/recall(B)', 'metrics/mAP50-95(B)'
    L = ['# Step 3: fix C (NWD constant 12.8 -> 0.02), 30 epochs from scratch', '',
         f'Written {now()} by code/queue_dec11.py. Sources: `runs_backup_nwdfix/results.csv` (new) and '
         '`runs_backup/results.csv` (original run), same epochs. Values in % (val set, 2600 images).', '',
         '## The change', '', f'Code copy `code/UAVDETR_nwdfix/` (original code untouched), one line in '
         f'`ultralytics/models/utils/loss.py`:', '', f'```\n- {OLD_CALL}\n+ {NEW_CALL}\n```', '',
         'Why 0.02: the boxes are normalized (0..1, see the check), so C = 12.8 (a pixel-scale constant) makes NWD ~1 for '
         'every pair. 12.8 px / 640 = 0.02.', '',
         f'Box check on the first training batch, before any weight update: `{check.name}` '
         f'({"PASS" if "RESULT: PASS" in check.read_text(encoding="utf-8") else "see file"}).', '',
         'Training settings: runs_backup/train.log line 34 (batch 8, imgsz 640, seed 0, deterministic, AdamW lr0 1e-4, '
         'warmup 2000 iters, mosaic 0, amp off, from scratch), only epochs = 30.', '',
         '| epoch | R original | R fix C | diff | mAP50-95 original | mAP50-95 fix C | diff |', '|---|---|---|---|---|---|---|']
    xs, ro, rn, mo, mn = [], [], [], [], []
    for e in range(1, 31):
        if e not in new or e not in old:
            continue
        a, b = float(old[e][R]) * 100, float(new[e][R]) * 100
        c, d = float(old[e][M]) * 100, float(new[e][M]) * 100
        L.append(f'| {e} | {a:.2f} | {b:.2f} | {b - a:+.2f} | {c:.2f} | {d:.2f} | {d - c:+.2f} |')
        xs.append(e); ro.append(a); rn.append(b); mo.append(c); mn.append(d)
    png = RES / 'exp_nwd_fix.png'
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for k, (o, n, t) in enumerate(((ro, rn, 'Recall (val, %)'), (mo, mn, 'mAP50-95 (val, %)'))):
            ax[k].plot(xs, o, color='#888888', label='original (C = 12.8)')
            ax[k].plot(xs, n, color='#1f77b4', label='fix C (C = 0.02)')
            ax[k].set_title(t); ax[k].set_xlabel('epoch'); ax[k].grid(alpha=.3); ax[k].legend()
        fig.tight_layout(); fig.savefig(png, dpi=130)
        L += ['', f'![R and mAP50-95 per epoch]({png.name})']
    except Exception as e:
        L += ['', f'(plot failed: {e!r})']
    md.write_text('\n'.join(L) + '\n', encoding='utf-8')


# ------------------------------------------------------------------ step 4
ORIG_RUN = RUNS / 'dut' / 'uavdetr_b8_e100'  # = save_dir stored in the checkpoint (train.log line 34)
RES_BACKUP = F / 'runs_backup_resume'


RES_LAST = RES_BACKUP / 'last.pt'  # 2026-12-12: step 4 ALWAYS resumes from this file (survives a reset of D:)
RES_CHECK = RES / 'repro_resume_check.md'


def step4():
    md = RES / 'repro_final.md'
    if md.exists():
        return status('4 resume to 100', 'skipped (output exists)', md)
    RES_BACKUP.mkdir(parents=True, exist_ok=True)
    if last_epoch(RES_BACKUP / 'results.csv') < 100:
        if not RES_LAST.exists():  # first start: copy of the original epoch-67 checkpoint (runs_backup is only read)
            copy_atomic(F / 'runs_backup' / 'last.pt', RES_LAST)
            status('4 resume to 100', 'copied checkpoint', RES_LAST, f'from {F / "runs_backup" / "last.pt"} (unchanged)')
        # D: run dir (save_dir stored in the checkpoint): results.csv / best.pt / timing.csv so the new rows are
        # appended to epochs 1..N and best.pt is only replaced by a better epoch. Newest source first.
        prepare_resume_dir(ORIG_RUN, [RES_BACKUP, F / 'runs_backup'])
        last = RES_LAST
        info = ckpt_info(last, CODE / 'UAVDETR')
        log(f'checkpoint {last}: {info}')
        why = None
        if 'error' in info:
            why = f'checkpoint cannot be loaded: {info["error"]}'
        elif not info['has_optimizer']:
            why = 'checkpoint has no optimizer state (stripped final checkpoint) -> ultralytics cannot resume it'
        elif info['epochs'] != 100:
            why = f'checkpoint was trained for epochs={info["epochs"]}, not 100'
        if why:
            md.write_text(f'# Step 4: resume NOT possible\n\n{why}\n\nCheckpoint info: `{json.dumps(info)}`\n\n'
                          'Per instructions, training was NOT restarted from scratch.\n', encoding='utf-8')
            return status('4 resume to 100', 'NOT POSSIBLE', md, why)
        status('4 resume to 100', 'started', RES_BACKUP,
               f'checkpoint epoch field {info["epoch"]} -> continue at epoch {info["epoch"] + 2}; '
               f'ETA ~{(99 - info["epoch"]) * 12.2 / 60:.1f} h; F: free {free_gb():.1f} GB')
        for attempt in range(1, 4):
            if last_epoch(RES_BACKUP / 'results.csv') >= 100:
                break
            prepare_resume_dir(ORIG_RUN, [RES_BACKUP, F / 'runs_backup'])
            info = ckpt_info(RES_LAST, CODE / 'UAVDETR')
            if 'error' in info:
                status('4 resume to 100', f'attempt {attempt}: checkpoint unreadable', RES_LAST, info['error'][-300:])
                break
            expect = info['epoch'] + 2
            rc = run([PY_UAV, CODE / 'queue_dec11_train.py', '--repo', CODE / 'UAVDETR', '--backup', RES_BACKUP,
                      '--resume', RES_LAST, '--expect-start-epoch', expect, '--check-md', RES_CHECK],
                     'train_resume', log_path=RES_BACKUP / 'train.log')
            if rc == 4:  # resume check failed before the first batch: do NOT retry, do NOT train from scratch
                return status('4 resume to 100', 'STOPPED: resume check FAILED', RES_CHECK,
                              f'expected to start at epoch {expect}; nothing trained; see {RES_CHECK.name}')
            status('4 resume to 100', f'attempt {attempt} exit {rc}', RES_BACKUP,
                   f'last epoch in results.csv: {last_epoch(RES_BACKUP / "results.csv")}; resume check: '
                   f'{"PASS" if RES_CHECK.exists() and "RESULT: PASS" in RES_CHECK.read_text(encoding="utf-8") else "?"}')
        if last_epoch(RES_BACKUP / 'results.csv') < 100:
            return status('4 resume to 100', 'INCOMPLETE', RES_BACKUP, 'see runs_backup_resume/train.log')
    js, lf = LOGS / 'repro_final_test.json', LOGS / 'repro_final_test.log'
    if not js.exists():
        run([PY_UAV, CODE / 'queue_dec11_dut_eval.py', '--weights', RES_BACKUP / 'best.pt', '--split', 'test',
             '--imgsz', '640', '--name', 'test_resume_best', '--out-json', js], 'repro_final_test', log_path=lf)
    if not js.exists():
        return status('4 resume to 100', 'FAILED (test eval)', lf)
    rows = read_results_csv(RES_BACKUP / 'results.csv')
    r100 = next(r for r in rows if int(float(r['epoch'])) == 100)
    fit = lambda r: 0.1 * float(r['metrics/mAP50(B)']) + 0.9 * float(r['metrics/mAP50-95(B)'])  # noqa: E731
    best = max(rows, key=fit)
    cols = ('metrics/precision(B)', 'metrics/recall(B)', 'metrics/mAP50(B)', 'metrics/mAP50-95(B)')
    extra = ('## Val (2600 images), from `runs_backup_resume/results.csv`\n\n'
             '| epoch | P | R | mAP50 | mAP50-95 |\n|---|---|---|---|---|\n'
             + ''.join(f"| {lab} | " + ' | '.join(f'{float(r[c]):.5f}' for c in cols) + ' |\n'
                       for lab, r in (('100 (last)', r100), (f"{int(float(best['epoch']))} (best fitness = best.pt)", best)))
             + '\nEpochs 1-67 are the original run (copied from runs_backup/results.csv), 68-100 the resumed part.\n'
               f'Resume check (start epoch, lr, optimizer state taken from the checkpoint): `results/{RES_CHECK.name}`.\n'
               'Paper (Table 3, DUT): mAP50-95 67.15.\n\n## Test (2200 images), new best.pt\n\n')
    write_eval_md(md, 'Step 4: original run resumed from epoch 67 to 100', js, lf, extra)
    status('4 resume to 100', 'done', md)


# ------------------------------------------------------------------ GT experiment (CPU, parallel)
def gt_thread():
    out = RES / 'gt_as_dets'
    try:
        if (out / 'RESULTS.md').exists():
            return status('GT as dets', 'skipped (output exists)', out / 'RESULTS.md')
        if not train_available():
            out.mkdir(parents=True, exist_ok=True)
            fb, fd = free_gb(), free_gb('D:\\')
            (out / 'NOT_RUN.md').write_text(
                f'# GT experiment: not run ({now()})\n\n'
                'The LTS-P training data (needed for the GT boxes) is not on this machine '
                f'(`{LTSP / "train"}` does not exist; D: was wiped).\n\n'
                f'- Train.zip (Zenodo record 15853476): **{TRAIN_ZIP_BYTES:,} B = {TRAIN_ZIP_BYTES / 1e9:.2f} GB** '
                '(size from download_ltsp.ps1); extracted it is about as large again (77,293 jpg frames + labels).\n'
                f'- Free on F: now (user quota of the 5 GB share): **{fb:.2f} GB**. The zip alone would leave '
                f'{fb - TRAIN_ZIP_BYTES / 1e9:.2f} GB, not enough to extract it, and the queue needs ~1 GB on F: for '
                'checkpoints. **It does not fit on F:.**\n'
                f'- Free on D: now: {fd:.0f} GB (fits, but D: is wiped when the machine resets).\n\n'
                'Not downloaded (needs approval). After approval: '
                '`powershell -ExecutionPolicy Bypass -File F:\\seminar\\code\\ltsp\\download_ltsp.ps1` '
                '(downloads Train.zip to D: and extracts it), then run RESUME_QUEUE.bat again: this step and the ReID '
                'held-out check run by themselves.\n', encoding='utf-8')
            return status('GT as dets', 'not run (no train data)', out / 'NOT_RUN.md', 'download needs approval')
        status('GT as dets', 'started', out, 'CPU only (CUDA_VISIBLE_DEVICES empty), parallel to step 4, 19 held-out seqs')
        rc = run([PY_BOT, CODE / 'queue_dec11_gt.py', '--workers', '4'], 'gt_as_dets',
                 env=dict(ENV, CUDA_VISIBLE_DEVICES=''))
        ok = rc == 0 and (out / 'RESULTS.md').exists()
        if ok and (out / 'NOT_RUN.md').exists():  # our own note of 2026-12-11, now outdated: keep it, renamed
            os.replace(out / 'NOT_RUN.md', out / 'NOT_RUN_2026-12-11_superseded.md')
        status('GT as dets', 'done' if ok else 'FAILED', out / 'RESULTS.md' if ok else out,
               '' if rc == 0 else f'exit {rc}, see queue_logs/gt_as_dets.log')
    except Exception as e:
        status('GT as dets', 'ERROR', '', repr(e))


# ------------------------------------------------------------------ step 5 (added 2026-12-12, GPU, after step 4)
def step5():
    """ReID vs no ReID on 2 held-out TRAIN sequences (heldout_compare, same commands as step 2), TrackEval."""
    md = RES / 'reid_heldout' / 'RESULTS.md'
    if md.exists():
        return status('5 ReID held-out', 'skipped (output exists)', md)
    if not bot_copy():
        return status('5 ReID held-out', 'FAILED', BOT, 'could not copy BoT-SORT to D:')
    status('5 ReID held-out', 'started', RES / 'reid_heldout', f'GPU; sequences {HELD19[:2]}; ETA ~10 min')
    st, r = heldout_compare()
    if st != 'done':
        return status('5 ReID held-out', st, RES / 'reid_heldout', r.get('reason', ''))
    L = ['# ReID vs no ReID, 2 held-out TRAIN sequences (TrackEval)', '',
         f'Written {now()} by code/queue_dec11.py (step 5). Same command as step 2 / baseline (ViA_yolov12n.pt, '
         'BoT-SORT, --img-size 1600, --track_buffer 60, --agnostic-nms); the only difference is --with-reid.', '',
         f'Sequences: {", ".join(r["seqs"])}. Sources: `trackeval_noreid.json`, `trackeval_reid.json` in this folder.', '',
         '| run | sequence | HOTA | DetA | AssA | IDSW |', '|---|---|---|---|---|---|']
    for tag in ('noreid', 'reid'):
        for s in r['seqs']:
            c = r[tag]['per_seq'][s]
            L.append(f"| {tag} | {s} | {c['HOTA']:.4f} | {c['DetA']:.4f} | {c['AssA']:.4f} | {c['IDSW']} |")
        c = r[tag]['combined']
        L.append(f"| **{tag}** | **combined** | **{c['HOTA']:.4f}** | **{c['DetA']:.4f}** | **{c['AssA']:.4f}** | "
                 f"**{c['IDSW']}** |")
    L += ['', 'Only 2 sequences: indicative, not a benchmark result.']
    md.write_text('\n'.join(L) + '\n', encoding='utf-8')
    status('5 ReID held-out', 'done', md)


# ------------------------------------------------------------------ main
def main():
    LOGS.mkdir(parents=True, exist_ok=True)
    # keep the machine awake while the queue runs (ES_CONTINUOUS | ES_SYSTEM_REQUIRED); no admin needed
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    (LOGS / 'queue.pid').write_text(f'{os.getpid()} {now()}\n')
    status('queue', 'started', f'pid {os.getpid()}', f'F: free {free_gb():.1f} GB')
    threads = [threading.Thread(target=gt_thread, daemon=True), threading.Thread(target=prep_ltsp_test, daemon=True)]
    for t in threads:
        t.start()
    dut_ok = False
    try:
        dut_ok = prep_dut()
    except Exception:
        status('prep DUT', 'ERROR', '', traceback.format_exc()[-500:])
    for name, fn, needs_dut in (('1 DUT test', step1, True), ('2 ReID', step2, False),
                                ('3 NWD fix', step3, True), ('4 resume to 100', step4, True),
                                ('5 ReID held-out', step5, False)):
        if needs_dut and not dut_ok:
            status(name, 'SKIPPED', '', 'DUT-Anti-UAV not available (prep failed)')
            continue
        try:
            fn()
        except Exception:
            status(name, 'ERROR', '', traceback.format_exc()[-500:])
    for t in threads:
        t.join()
    status('queue', 'finished', STATUS)


if __name__ == '__main__':
    main()
