"""STEP 5: after training. Restartable: finished sequences / stages are skipped. All outputs go straight to F:.

  1. UAV-DETR detections on the 19 held-out sequences, then on the 98 test sequences (GPU, one process)
  2. held-out: BoT-SORT (no ReID, code/ltsp/track_from_dets.py, same settings as the 0.614 submission) at conf 0.3 / 0.4 / 0.5,
     TrackEval; the conf with the best HOTA is chosen here, never on test
  3. test: the same tracker with that conf -> submissions/uavdetr_ltsp_noreid.zip via code/ltsp/check_submission.py
Reads best.pt from F:\\seminar\\runs_ltsp_backup. Writes finish_summary.json; each stage logs to PROGRESS.md.
"""
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PY_UAV = r'D:\seminar_env\envs\uavdetr\python.exe'
PY_BOT = r'D:\seminar_env\envs\yolov12_botsort\python.exe'
CODE = Path(r'F:\seminar\code')
DATA = Path(r'D:\seminar_env\datasets\LTS-P')
BAK = Path(r'F:\seminar\runs_ltsp_backup')
RES = Path(r'F:\seminar\results\ltsp_uavdetr')
OUT = BAK / 'outputs'
WEIGHTS = BAK / 'best.pt'
ZIP = Path(r'F:\seminar\submissions\uavdetr_ltsp_noreid.zip')
CONFS = (0.3, 0.4, 0.5)
WORKERS = int(os.environ.get('TRACK_WORKERS', '16'))
ENV = dict(os.environ, PYTHONNOUSERSITE='1', PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1', OMP_NUM_THREADS='1',
           OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
           YOLO_CONFIG_DIR=r'D:\seminar_env\yolo-config', TORCH_HOME=r'D:\seminar_env\torch-cache',
           TEMP=r'D:\seminar_env\tmp', TMP=r'D:\seminar_env\tmp')
MAN = json.loads((DATA / 'manifest.json').read_text())


def progress(msg):
    print(f'{dt.datetime.now():%H:%M:%S} {msg}', flush=True)
    with open(RES / 'PROGRESS.md', 'a', encoding='utf-8') as f:
        f.write(f'- {dt.datetime.now():%H:%M} {msg}\n')


def run(cmd, log):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f'{log}.log', 'a', encoding='utf-8') as f:
        f.write(f'\n===== {dt.datetime.now()} {" ".join(map(str, cmd))}\n')
        f.flush()
        rc = subprocess.run(list(map(str, cmd)), env=ENV, stdout=f, stderr=subprocess.STDOUT).returncode
    if rc:
        progress(f'STEP 5 FAILED: {log} (exit {rc}), see {OUT / (log + ".log")}')
        raise SystemExit(rc)


def missing(folder, seqs):
    return [s for s in seqs if not (folder / f'{s}.txt').exists()]


def detect(split):
    m, d = MAN[split], OUT / f'dets_{split}'
    if missing(d, m['seqs']):
        run([PY_UAV, '-X', 'utf8', CODE / 'ltsp_uavdetr' / 'detect.py', '--weights', WEIGHTS, '--frames-root', m['frames_root'],
             '--out-dir', d, '--seqs', *m['seqs']], f'detect_{split}')
    assert not missing(d, m['seqs'])
    progress(f'STEP 5 detections {split} DONE ({len(m["seqs"])} sequences) -> {d}')


def track(split, conf, workers):
    m, t = MAN[split], OUT / f'tracks_{split}_conf{conf}'
    todo = missing(t, m['seqs'])
    if todo:
        # longest first, so one long sequence does not run alone at the end
        todo.sort(key=lambda s: -(OUT / f'dets_{split}' / f'{s}.txt').stat().st_size)
        run([PY_BOT, '-X', 'utf8', CODE / 'ltsp' / 'track_from_dets.py', '--frames-root', m['frames_root'], '--first-frame-dir',
             m['first_frame_dir'], '--dets-dir', OUT / f'dets_{split}', '--out-dir', t, '--conf-thres', conf,
             '--workers', workers, '--seqs', *todo], f'track_{split}_conf{conf}')
    assert not missing(t, m['seqs'])
    return t


def evaluate(txt_dir, name):
    m, js = MAN['heldout'], RES / f'heldout_{name}.json'
    if not js.exists():
        data = OUT / 'trackeval' / name / name / 'data'
        data.mkdir(parents=True, exist_ok=True)
        for s in m['seqs']:
            (data / f'{s}.txt').write_bytes((Path(txt_dir) / f'{s}.txt').read_bytes())
        run([PY_BOT, '-X', 'utf8', CODE / 'ltsp' / 'eval_trackeval.py', '--gt-folder', m['gt_folder'], '--trackers-folder',
             OUT / 'trackeval' / name, '--tracker', name, '--seqmap', m['seqmap'], '--out-json', js], f'eval_{name}')
    return json.loads(js.read_text())['combined']


def heldout_conf(conf):
    return conf, evaluate(track('heldout', conf, max(1, WORKERS // len(CONFS))), f'uavdetr_conf{conf}')


def main():
    assert WEIGHTS.exists()
    chk = RES / 'preproc_check_final.json'  # detect.py must reproduce the validator's mAP50-95 within 1 point, else stop here
    if not (chk.exists() and json.loads(chk.read_text())['result'] == 'PASS'):
        run([PY_UAV, '-X', 'utf8', CODE / 'ltsp_uavdetr' / 'check_preproc.py', '--weights', WEIGHTS, '--tag', 'final'], 'check_preproc')
    detect('heldout')
    with ThreadPoolExecutor(4) as ex:
        test_dets = ex.submit(detect, 'test')  # GPU, while the CPU does the held-out part
        scores = dict(ex.map(heldout_conf, CONFS))
        conf = max(scores, key=lambda c: scores[c]['HOTA'])
        progress('STEP 5 held-out DONE: ' + '; '.join(f'conf {c}: HOTA {v["HOTA"]:.4f} DetA {v["DetA"]:.4f} AssA {v["AssA"]:.4f} '
                 f'IDSW {v["IDSW"]}' for c, v in scores.items()) + f' -> conf {conf}')
        test_dets.result()
    t = track('test', conf, WORKERS)
    progress(f'STEP 5 test tracking DONE -> {t}')
    if not ZIP.exists():
        m = MAN['test']
        run([PY_UAV, '-X', 'utf8', CODE / 'ltsp' / 'check_submission.py', '--dir', t, '--frames-root', m['frames_root'],
             '--first-frame-dir', m['first_frame_dir'], '--zip', ZIP], 'zip_noreid')
    with zipfile.ZipFile(ZIP) as z, zipfile.ZipFile(ZIP.parent / 'baseline_yolov12.zip') as z0:
        names_ok = sorted(z.namelist()) == sorted(z0.namelist())
        rows, cols, empty = 0, set(), []
        for n in z.namelist():
            lines = z.read(n).decode().splitlines()
            rows += len(lines)
            cols |= {len(l.split(',')) for l in lines}
            if not lines:
                empty.append(n)
        s = dict(zip=str(ZIP), md5=hashlib.md5(ZIP.read_bytes()).hexdigest(), bytes=ZIP.stat().st_size, files=len(z.namelist()),
                 same_names_as_baseline_zip=names_ok, columns=sorted(cols), empty_files=empty, rows=rows, conf=conf, heldout=scores,
                 finished=f'{dt.datetime.now():%Y-%m-%d %H:%M:%S}')
    ok = names_ok and cols == {9} and not empty and s['files'] == 98
    s['verified'] = ok
    (RES / 'finish_summary.json').write_text(json.dumps(s, indent=1))
    progress(f'STEP 5 ZIP {"VERIFIED" if ok else "PROBLEM"}: {ZIP} files {s["files"]} columns {s["columns"]} empty {len(empty)} '
             f'rows {rows} md5 {s["md5"]}')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
