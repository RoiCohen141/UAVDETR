"""Guard for running the LTS-P baseline on the GPU WHILE the UAV-DETR training runs (2026-11-29).

Every 30 s:
  1. training speed: the latest tqdm rate (s/it) of the training from D:\\seminar_env\\runs\\dut\\train.log
     (only training iterations >= 30 of an epoch; validation lines and the slow first iterations are ignored).
     Reference speed without the baseline: REF_S_IT = 1.02 s/it (epochs 1-2 on 2026-11-29).
     If it is > LIMIT (= +15 %) in STRIKES consecutive readings -> stop the baseline.
  2. GPU memory: nvidia-smi memory.free < MIN_FREE_MIB -> stop the baseline.
  3. copies every finished per-sequence txt of the baseline + pipeline.log + TrackEval json to
     F:\\seminar\\submissions\\partial\\ (D: can be wiped by a desktop reset; F: survives).
"Stop" = kill the ltsp_pipeline.py process tree (pipeline + predict_track3.py). The training is never touched.
The guard exits after the pipeline has ended (final copy first). Log: D:\\seminar_env\\runs\\ltsp\\gpu_guard.log (+ copy on F:).

  D:\\seminar_env\\envs\\uavdetr\\python.exe -X utf8 F:\\seminar\\code\\ltsp\\gpu_guard.py
"""
import datetime
import re
import shutil
import statistics
import subprocess
import time
from pathlib import Path

TRAIN_LOG = Path(r'D:\seminar_env\runs\dut\train.log')
RUNS = Path(r'D:\seminar_env\runs\ltsp')
PARTIAL = Path(r'F:\seminar\submissions\partial')
LOG = RUNS / 'gpu_guard.log'
REF_S_IT, LIMIT, STRIKES, MIN_FREE_MIB, EVERY = 1.02, 1.02 * 1.15, 4, 1024, 30
SYNC = [(RUNS / 'baseline_yolov12' / 'test', PARTIAL / 'baseline_yolov12' / 'test', '*.txt'),
        (RUNS / 'baseline_yolov12' / 'heldout', PARTIAL / 'baseline_yolov12' / 'heldout', '*.txt'),
        (RUNS / 'trackeval', PARTIAL / 'trackeval', '*.json'),
        (RUNS, PARTIAL, 'pipeline.log'), (RUNS, PARTIAL, 'gpu_guard.log')]
RATE = re.compile(r'^\s+\d+/100\s.*?\|\s*(\d+)/(\d+)\s*\[[^\]]*?,\s*([\d.]+)(s/it|it/s)\]')


def log(msg):
    line = f'[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}'
    print(line, flush=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def train_s_it():
    """Latest training rate in s/it, or None (validation phase, epoch start, log not readable)."""
    try:
        with open(TRAIN_LOG, 'rb') as f:
            f.seek(max(0, TRAIN_LOG.stat().st_size - 65536))
            tail = f.read().decode('utf-8', 'replace')
    except OSError:
        return None
    for line in reversed(re.split(r'[\r\n]+', tail)):
        if 'Class' in line and 'Images' in line:      # validation progress bar is the latest -> no training rate now
            return None
        m = RATE.match(line)
        if m:
            it, rate, unit = int(m.group(1)), float(m.group(3)), m.group(4)
            if it < 30:
                return None
            return rate if unit == 's/it' else 1.0 / rate
    return None


def gpu_free_mib():
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, timeout=30).stdout
        return int(out.strip().splitlines()[0])
    except Exception:
        return None


def pipeline_pids():
    out = subprocess.run(['powershell', '-NoProfile', '-Command',
                          "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
                          "Where-Object { $_.CommandLine -match 'ltsp_pipeline' } | ForEach-Object { $_.ProcessId }"],
                         capture_output=True, text=True).stdout.split()
    return [int(p) for p in out if p.isdigit()]


def sync():
    n = 0
    for src_dir, dst_dir, pat in SYNC:
        if not src_dir.exists():
            continue
        for src in src_dir.glob(pat):
            dst = dst_dir / src.name
            try:
                if dst.exists() and dst.stat().st_size == src.stat().st_size and src.suffix != '.log':
                    continue
                dst_dir.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_name(dst.name + '.tmp')
                shutil.copyfile(src, tmp)
                tmp.replace(dst)
                n += src.suffix != '.log'
            except OSError as e:
                log(f'copy to F: failed for {src}: {e!r}')
    return n


def stop(reason):
    pids = pipeline_pids()
    log(f'STOPPING the baseline: {reason}; killing pipeline tree {pids} (training untouched)')
    for p in pids:
        subprocess.run(['taskkill', '/PID', str(p), '/T', '/F'], capture_output=True)
    (RUNS / 'STOPPED_BY_GUARD.txt').write_text(f'{datetime.datetime.now()} {reason}\n')


def main():
    log(f'guard start: limit {LIMIT:.3f} s/it (ref {REF_S_IT} +15 %) x{STRIKES}, min free {MIN_FREE_MIB} MiB')
    seen, strikes, rates, t_start = False, 0, [], time.time()
    while True:
        running = bool(pipeline_pids())
        seen |= running
        if not running and (seen or time.time() - t_start > 600):
            sync()
            log(f'pipeline not running -> guard ends. training s/it while guarded: '
                f'median {statistics.median(rates):.3f} over {len(rates)} readings' if rates else 'pipeline not running -> guard ends')
            sync()
            return
        r, free = train_s_it(), gpu_free_mib()
        if r is not None:
            rates.append(r)
            strikes = strikes + 1 if r > LIMIT else 0
        if len(rates) % 20 == 1 or (r and r > LIMIT):
            log(f'training {r if r is None else round(r, 3)} s/it, GPU free {free} MiB, strikes {strikes}, '
                f'new files copied to F: {sync()}')
        else:
            sync()
        if running and strikes >= STRIKES:
            stop(f'training slowed to {r:.3f} s/it (> {LIMIT:.3f}) in {STRIKES} readings in a row')
        elif running and free is not None and free < MIN_FREE_MIB:
            stop(f'GPU free memory {free} MiB < {MIN_FREE_MIB}')
        time.sleep(EVERY)


if __name__ == '__main__':
    main()
