"""GPU pipeline for the LTS-P (Codabench 17900) experiments. Starts by itself when the UAV-DETR training is over.

Stages (each one is skipped if its outputs already exist, so the script can simply be started again after a crash):
  A   baseline YOLOv12 + BoT-SORT (base code, tools/predict_track3.py unchanged) on the TEST set
        -> F:\\seminar\\submissions\\baseline_yolov12.zip
  B1  UAV-DETR (best.pt from the DUT-Anti-UAV training) zero-shot on held-out TRAIN sequences, thermal 1ch->3ch,
        detections -> same BoT-SORT settings -> TrackEval (HOTA, DetA, AssA...), for each input size in --imgsz-list;
        the size with the best HOTA is used for the test set
  B2  UAV-DETR on the TEST set with that size -> F:\\seminar\\submissions\\uavdetr_zeroshot.zip
  A2  baseline on the same held-out TRAIN sequences + TrackEval, to have a comparison for B1
        (caution: the baseline weights were trained on the competition training set -> optimistic number)
Nothing is uploaded anywhere. Logs: D:\\seminar_env\\runs\\ltsp\\pipeline.log ; status: RUNS\\STATUS.txt

  python ltsp_pipeline.py                      # wait for the training, then run A, B1, B2, A2
  python ltsp_pipeline.py --no-wait --stages A # start a stage by hand right now (GPU must be free!)
"""
import argparse
import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PY_UAV = r'D:\seminar_env\envs\uavdetr\python.exe'
PY_BOT = r'D:\seminar_env\envs\yolov12_botsort\python.exe'
CODE = Path(r'F:\seminar\code')
LTSP = CODE / 'ltsp'
BOT = CODE / 'YOLOv12-BoT-SORT-ReID' / 'BoT-SORT'
ROOT = Path(r'D:\seminar_env\datasets\LTS-P')
RUNS = Path(r'D:\seminar_env\runs\ltsp')
SUBS = Path(r'F:\seminar\submissions')
TRAIN_RUN = Path(r'D:\seminar_env\runs\dut\uavdetr_b8_e100')
LOG = RUNS / 'pipeline.log'
BASE_WEIGHTS = './yolov12/weights/ViA_yolov12n.pt'   # trained 2025-07-28 on the competition data (see SUBMISSION_NOTES.md)

ENV = dict(os.environ, PYTHONNOUSERSITE='1', PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1',
           HF_HOME=r'D:\seminar_env\hf-cache', TORCH_HOME=r'D:\seminar_env\torch-cache',
           YOLO_CONFIG_DIR=r'D:\seminar_env\yolo-config', TEMP=r'D:\seminar_env\tmp', TMP=r'D:\seminar_env\tmp')


def log(msg):
    line = f'[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}'
    print(line, flush=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write(line + '\n')
    (RUNS / 'STATUS.txt').write_text(line + '\n', encoding='utf-8')


def run(cmd, name, cwd=None):
    """Run a command, append its output to RUNS/<name>.log, return the exit code."""
    lf = RUNS / f'{name}.log'
    log(f'RUN {name}: {" ".join(str(c) for c in cmd)}')
    t0 = time.time()
    with open(lf, 'a', encoding='utf-8', errors='replace') as f:
        f.write(f'\n===== {datetime.datetime.now()} {" ".join(str(c) for c in cmd)}\n')
        f.flush()
        rc = subprocess.run([str(c) for c in cmd], cwd=cwd, env=ENV, stdout=f, stderr=subprocess.STDOUT).returncode
    log(f'  -> exit {rc} after {time.time() - t0:.0f}s (log: {lf})')
    return rc


def training_running():
    out = subprocess.run(['powershell', '-NoProfile', '-Command',
                          "(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
                          "Where-Object { $_.CommandLine -match 'run_uavdetr_dut' } | Measure-Object).Count"],
                         capture_output=True, text=True).stdout.strip()
    return out not in ('', '0')


def wait_for_training():
    done, gave_up = TRAIN_RUN / 'TRAINING_DONE.txt', TRAIN_RUN / 'TRAINING_GAVE_UP.txt'
    idle_since = None
    while True:
        if done.exists():
            log('training finished (TRAINING_DONE.txt)')
            return
        if gave_up.exists():
            log('WARNING: training gave up after 10 attempts; continuing with whatever best.pt exists')
            return
        if training_running():
            idle_since = None
        else:
            idle_since = idle_since or time.time()
            if time.time() - idle_since > 15 * 60:
                log('WARNING: no training process for 15 min and no DONE marker; GPU is free, continuing')
                return
        log('waiting for UAV-DETR training...') if int(time.time()) % 3600 < 60 else None
        time.sleep(60)


def manifest():
    return json.loads((ROOT / 'manifest.json').read_text())


def seq_done(out_dir, seqs):
    return [s for s in seqs if (Path(out_dir) / f'{s}.txt').exists()]


def make_view(name, split, seqs):
    """Folder shaped like predict_track3.py wants (<source>/Test_imgs/<seq>/, <source>/TestLabels_FirstFrameOnly/)
    built from NTFS junctions (no copies, no admin), so the base code needs no change."""
    m = manifest()[split]
    view = ROOT / 'views' / name
    if view.exists():
        subprocess.run(['cmd', '/c', 'rmdir', '/s', '/q', str(view)], capture_output=True)  # junctions: removes links only
    (view / 'Test_imgs').mkdir(parents=True)
    for s in seqs:
        subprocess.run(['cmd', '/c', 'mklink', '/J', str(view / 'Test_imgs' / s), str(Path(m['frames_root']) / s)],
                       capture_output=True, check=True)
    subprocess.run(['cmd', '/c', 'mklink', '/J', str(view / 'TestLabels_FirstFrameOnly'), str(m['first_frame_dir'])],
                   capture_output=True, check=True)
    return str(view).replace('\\', '/') + '/'


def base_dir(imgsz):
    """1600 = the original baseline (folder name unchanged); any other size gets its own folder (2026-12-01)."""
    return RUNS / ('baseline_yolov12' if imgsz == 1600 else f'baseline_yolov12_{imgsz}')


def baseline(split, tag, imgsz=1600):
    m = manifest()[split]
    bdir = base_dir(imgsz)
    out = bdir / tag
    out.mkdir(parents=True, exist_ok=True)
    sfx = '' if imgsz == 1600 else f'_{imgsz}'
    for attempt in range(1, 4):
        todo = [s for s in m['seqs'] if s not in seq_done(out, m['seqs'])]
        if not todo:
            break
        log(f'baseline {tag} imgsz {imgsz}: {len(todo)} sequences to do (attempt {attempt})')
        src = make_view(f'baseline_{tag}{sfx}_todo', split, todo)
        run([PY_BOT, 'tools/predict_track3.py', '--weights', BASE_WEIGHTS, '--source', src, '--img-size', str(imgsz),
             '--device', '0', '--track_buffer', '60', '--agnostic-nms', '--hide-labels-name', '--nosave',
             '--project', str(bdir / '_img'), '--save_path_answer', str(out)],
            f'baseline_{tag}{sfx}', cwd=BOT)
    left = [s for s in m['seqs'] if s not in seq_done(out, m['seqs'])]
    if left:
        log(f'baseline {tag}: STILL MISSING {len(left)} sequences: {left[:5]}')
    return out, not left


def zip_submission(txt_dir, zip_path, split):
    m = manifest()[split]
    return run([PY_UAV, LTSP / 'check_submission.py', '--dir', txt_dir, '--frames-root', m['frames_root'],
                '--first-frame-dir', m['first_frame_dir'], '--zip', zip_path], f'zip_{Path(zip_path).stem}') == 0


def evaluate(txt_dir, tracker_name):
    m = manifest()['heldout']
    # TrackEval wants <trackers-folder>/<tracker>/data/<seq>.txt
    tf = RUNS / 'trackeval' / tracker_name
    (tf / tracker_name / 'data').mkdir(parents=True, exist_ok=True)
    for s in m['seqs']:
        src = Path(txt_dir) / f'{s}.txt'
        (tf / tracker_name / 'data' / f'{s}.txt').write_bytes(src.read_bytes())
    out_json = RUNS / 'trackeval' / f'{tracker_name}.json'
    rc = run([PY_BOT, LTSP / 'eval_trackeval.py', '--gt-folder', m['gt_folder'], '--trackers-folder', tf,
              '--tracker', tracker_name, '--seqmap', m['seqmap'], '--out-json', out_json], f'eval_{tracker_name}')
    return json.loads(out_json.read_text())['combined'] if rc == 0 and out_json.exists() else None


def uavdetr(split, imgsz, weights):
    m = manifest()[split]
    tag = f'{split}_{imgsz}'
    dets, trk = RUNS / 'uavdetr' / f'dets_{tag}', RUNS / 'uavdetr' / f'tracks_{tag}'
    for attempt in range(1, 4):
        if len(seq_done(dets, m['seqs'])) == len(m['seqs']):
            break
        run([PY_UAV, LTSP / 'uavdetr_detect.py', '--weights', weights, '--frames-root', m['frames_root'],
             '--out-dir', dets, '--imgsz', imgsz, '--half', '--batch', 8, '--device', '0'], f'uavdetr_detect_{tag}')
    if len(seq_done(dets, m['seqs'])) != len(m['seqs']):
        log(f'uavdetr {tag}: detections incomplete')
        return None
    run([PY_BOT, LTSP / 'track_from_dets.py', '--frames-root', m['frames_root'], '--first-frame-dir', m['first_frame_dir'],
         '--dets-dir', dets, '--out-dir', trk, '--workers', 8, '--skip-existing'], f'track_{tag}')
    return trk if len(seq_done(trk, m['seqs'])) == len(m['seqs']) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stages', default='A,B1,B2,A2')
    ap.add_argument('--no-wait', action='store_true')
    ap.add_argument('--imgsz-list', type=int, nargs='+', default=[640, 960, 1280])  # 960: UAVs (9.6x8.1 px native) land at ~14 px, like DUT at 640
    ap.add_argument('--weights', default=str(TRAIN_RUN / 'weights' / 'best.pt'))
    ap.add_argument('--base-imgsz', type=int, default=1600,
                    help='baseline input size (stages A/A2); != 1600 -> own folder baseline_yolov12_<size>, zip baseline_imgsz<size>.zip')
    a = ap.parse_args()
    stages = a.stages.split(',')
    RUNS.mkdir(parents=True, exist_ok=True)
    SUBS.mkdir(parents=True, exist_ok=True)
    log(f'pipeline start, stages {stages}, weights {a.weights}, baseline imgsz {a.base_imgsz}')
    if not a.no_wait:
        wait_for_training()

    if 'A' in stages:
        out, ok = baseline('test', 'test', a.base_imgsz)
        zname = 'baseline_yolov12.zip' if a.base_imgsz == 1600 else f'baseline_imgsz{a.base_imgsz}.zip'
        if ok and not (SUBS / zname).exists():
            zip_submission(out, SUBS / zname, 'test')

    best = None
    if 'B1' in stages or 'B2' in stages:
        if not Path(a.weights).exists():
            log(f'UAV-DETR weights not found: {a.weights} -> skipping B stages')
        else:
            if 'B1' in stages:
                for sz in a.imgsz_list:
                    jf = RUNS / 'trackeval' / f'uavdetr_heldout_{sz}.json'
                    if jf.exists():
                        continue
                    trk = uavdetr('heldout', sz, a.weights)
                    if trk:
                        evaluate(trk, f'uavdetr_heldout_{sz}')
            scores = {}
            for sz in a.imgsz_list:
                jf = RUNS / 'trackeval' / f'uavdetr_heldout_{sz}.json'
                if jf.exists():
                    scores[sz] = json.loads(jf.read_text())['combined']['HOTA']
            if scores:
                best = max(scores, key=scores.get)
                log(f'held-out HOTA by input size: {scores} -> using {best} for the test set')
            if 'B2' in stages:
                sz = best or a.imgsz_list[-1]
                trk = uavdetr('test', sz, a.weights)
                if trk and not (SUBS / 'uavdetr_zeroshot.zip').exists():
                    zip_submission(trk, SUBS / 'uavdetr_zeroshot.zip', 'test')

    if 'A2' in stages:
        out, ok = baseline('heldout', 'heldout', a.base_imgsz)
        tname = 'baseline_heldout' if a.base_imgsz == 1600 else f'baseline_heldout_{a.base_imgsz}'
        if ok and not (RUNS / 'trackeval' / f'{tname}.json').exists():
            evaluate(out, tname)

    # one-page summary
    lines = ['# LTS-P results (held-out = TRAIN sequences, TrackEval; fractions, 1.0 = perfect)', '',
             '| run | HOTA | DetA | AssA | MOTA | IDF1 |', '|---|---|---|---|---|---|']
    for jf in sorted((RUNS / 'trackeval').glob('*.json')):
        c = json.loads(jf.read_text())['combined']
        lines.append(f"| {jf.stem} | {c['HOTA']:.4f} | {c['DetA']:.4f} | {c['AssA']:.4f} | {c['MOTA']:.4f} | {c['IDF1']:.4f} |")
    lines += ['', f'zips: {sorted(p.name for p in SUBS.glob("*.zip"))}', f'finished {datetime.datetime.now():%Y-%m-%d %H:%M}']
    (SUBS / 'RESULTS.md').write_text('\n'.join(lines) + '\n')
    log('pipeline finished; summary in ' + str(SUBS / 'RESULTS.md'))


if __name__ == '__main__':
    main()
