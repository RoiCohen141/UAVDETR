"""Unzip the LTS-P Zenodo archives into D:\\seminar_env\\datasets\\LTS-P\\{test,train}\\ (idempotent, path-safe)
and apply the official BB2P_02 correction to the test set (Zenodo 16601508: replace frames, video, first-frame txt).

  python ltsp_extract.py test      # Test.zip  -> test/TestImages, test/TestLabels_FirstFrameOnly, test/TestVideos (+ fix)
  python ltsp_extract.py train     # Train.zip -> train/...
"""
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(r'D:\seminar_env\datasets\LTS-P')


def safe_extract(zip_path, dest, allowed_tops=None):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    n_new = n_skip = 0
    with zipfile.ZipFile(zip_path) as z:
        for i in z.infolist():
            parts = i.filename.replace('\\', '/').split('/')
            if '..' in parts or i.filename.startswith('/') or ':' in parts[0]:
                raise ValueError(f'unsafe member name in {zip_path}: {i.filename}')
            if allowed_tops and parts[0] not in allowed_tops:
                raise ValueError(f'unexpected top-level entry in {zip_path}: {i.filename}')
            if i.is_dir():
                continue
            out = dest.joinpath(*parts)
            if out.exists() and out.stat().st_size == i.file_size:
                n_skip += 1
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            with z.open(i) as src, open(out, 'wb') as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            n_new += 1
    print(f'{zip_path.name}: {n_new} files written, {n_skip} already there -> {dest}', flush=True)


def apply_bb2p_fix():
    fix = ROOT / 'raw' / 'BB2P_02_corrected.zip'
    if not fix.exists():
        raise SystemExit('BB2P_02_corrected.zip not downloaded yet')
    marker = ROOT / 'test' / '.bb2p_02_fixed'
    if marker.exists():
        print('BB2P_02 correction already applied')
        return
    tmp = ROOT / 'tmp_bb2p'
    if tmp.exists():
        shutil.rmtree(tmp)
    safe_extract(fix, tmp)
    src = tmp / 'BB2P_02'
    frames = sorted(src.glob('*.jpg'))
    assert len(frames) == 1240, f'expected 1240 corrected frames, found {len(frames)}'
    old = ROOT / 'test' / 'TestImages' / 'BB2P_02'
    n_old = len(list(old.glob('*.jpg'))) if old.exists() else 0
    if old.exists():
        shutil.rmtree(old)
    shutil.copytree(src, old)
    shutil.copy2(tmp / 'BB2P_02.mp4', ROOT / 'test' / 'TestVideos' / 'BB2P_02.mp4')
    shutil.copy2(tmp / 'BB2P_02.txt', ROOT / 'test' / 'TestLabels_FirstFrameOnly' / 'BB2P_02.txt')
    shutil.rmtree(tmp)
    marker.write_text(f'BB2P_02: {n_old} original frames replaced by {len(frames)} corrected frames\n')
    print(marker.read_text().strip())


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'test'
    if what == 'test':
        safe_extract(ROOT / 'raw' / 'Test.zip', ROOT / 'test', {'TestImages', 'TestLabels_FirstFrameOnly', 'TestVideos'})
        apply_bb2p_fix()
        n = sum(1 for _ in (ROOT / 'test' / 'TestImages').glob('*/*.jpg'))
        print(f'test frames on disk: {n} (expected 74537 after the correction)')
    elif what == 'train':
        safe_extract(ROOT / 'raw' / 'Train.zip', ROOT / 'train')
    else:
        raise SystemExit('usage: ltsp_extract.py test|train')
