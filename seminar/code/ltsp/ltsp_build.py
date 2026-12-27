"""Build everything the experiments need from the extracted LTS-P folders (idempotent, CPU only):
  * held-out TRAIN subset: up to 2 sequences per scenario category (1 if the category has <= 2 sequences), seed 0
  * heldout/first_frame/<seq>.txt   = frame-1 rows of the GT, same format as the test set's TestLabels_FirstFrameOnly
  * heldout/mot_gt/<seq>/{seqinfo.ini, gt/gt.txt}  + heldout/seqmap.txt   -> TrackEval (MOTChallenge layout)
  * manifest.json                   = all paths used by ltsp_pipeline.py
Prints dataset statistics (sequences/frames per category, GT classes/confidences, box sizes).
"""
import collections
import json
import random
from pathlib import Path

import numpy as np

ROOT = Path(r'D:\seminar_env\datasets\LTS-P')
TEST, TRAIN, HELD = ROOT / 'test', ROOT / 'train', ROOT / 'heldout'
IMG_W, IMG_H = 640, 512


def cat(seq):
    return seq.rsplit('_', 1)[0]


def frames_of(root, seq):
    return sorted((root / seq).glob('*.jpg'))


def main():
    t_img, t_lab = TEST / 'TestImages', TEST / 'TestLabels_FirstFrameOnly'
    r_img, r_lab = TRAIN / 'TrainImages', TRAIN / 'TrainLabels'
    test_seqs = sorted(p.name for p in t_img.iterdir() if p.is_dir())
    train_seqs = sorted(p.name for p in r_img.iterdir() if p.is_dir())
    n_test = {s: len(frames_of(t_img, s)) for s in test_seqs}
    n_train = {s: len(frames_of(r_img, s)) for s in train_seqs}
    assert len(test_seqs) == 98 and sum(n_test.values()) == 74537, (len(test_seqs), sum(n_test.values()))
    assert len(train_seqs) == 102 and sum(n_train.values()) == 77293, (len(train_seqs), sum(n_train.values()))
    assert all((t_lab / f'{s}.txt').exists() for s in test_seqs)
    assert all((r_lab / f'{s}.txt').exists() for s in train_seqs)
    print(f'test: {len(test_seqs)} sequences, {sum(n_test.values())} frames | train: {len(train_seqs)} sequences, {sum(n_train.values())} frames')

    print('\ncategory      train(seq/frames)   test(seq/frames)')
    for c in sorted({cat(s) for s in train_seqs + test_seqs}):
        a = [s for s in train_seqs if cat(s) == c]
        b = [s for s in test_seqs if cat(s) == c]
        print(f'  {c:9s} {len(a):6d} / {sum(n_train[s] for s in a):6d}   {len(b):6d} / {sum(n_test[s] for s in b):6d}')

    # ---- GT statistics (train) ----
    cols = collections.defaultdict(set)
    w, h, ids_per_seq, gt_frames_ok = [], [], {}, True
    for s in train_seqs:
        d = np.loadtxt(r_lab / f'{s}.txt', delimiter=',', ndmin=2)
        assert d.shape[1] == 9, (s, d.shape)
        cols['conf'] |= set(np.unique(d[:, 6]).tolist())
        cols['class'] |= set(np.unique(d[:, 7]).tolist())
        cols['vis_min'].add(float(d[:, 8].min()))
        w += d[:, 4].tolist(); h += d[:, 5].tolist()
        ids_per_seq[s] = len(np.unique(d[:, 1]))
        gt_frames_ok &= (d[:, 0].min() >= 1 and d[:, 0].max() <= n_train[s])
    w, h = np.array(w), np.array(h)
    print(f'\ntrain GT: conf values {sorted(cols["conf"])}, class values {sorted(cols["class"])}, GT frame ids inside 1..N: {gt_frames_ok}')
    print(f'  {len(w)} boxes, median w x h = {np.median(w):.1f} x {np.median(h):.1f} px, <32x32: {100 * np.mean(w * h < 1024):.1f} %, '
          f'UAV tracks per sequence: min {min(ids_per_seq.values())} median {int(np.median(list(ids_per_seq.values())))} max {max(ids_per_seq.values())}')

    # ---- held-out selection ----
    rng = random.Random(0)
    held = []
    for c in sorted({cat(s) for s in train_seqs}):
        cand = [s for s in train_seqs if cat(s) == c]
        k = 1 if len(cand) <= 2 else 2
        held += sorted(rng.sample(cand, k))
    print(f'\nheld-out train sequences ({len(held)}, {sum(n_train[s] for s in held)} frames): {held}')

    (HELD / 'first_frame').mkdir(parents=True, exist_ok=True)
    (HELD / 'mot_gt').mkdir(parents=True, exist_ok=True)
    for s in held:
        lines = (r_lab / f'{s}.txt').read_text().splitlines()
        first = [l for l in lines if l.split(',')[0] == '1']
        (HELD / 'first_frame' / f'{s}.txt').write_text(''.join(l + '\n' for l in first))
        g = HELD / 'mot_gt' / s
        (g / 'gt').mkdir(parents=True, exist_ok=True)
        (g / 'gt' / 'gt.txt').write_text(''.join(l + '\n' for l in lines if l.strip()))
        (g / 'seqinfo.ini').write_text(
            f'[Sequence]\nname={s}\nimDir=img1\nframeRate=30\nseqLength={n_train[s]}\nimWidth={IMG_W}\nimHeight={IMG_H}\nimExt=.jpg\n')
    (HELD / 'seqmap.txt').write_text('name\n' + ''.join(f'{s}\n' for s in held))

    man = dict(
        root=str(ROOT),
        test=dict(frames_root=str(t_img), first_frame_dir=str(t_lab), seqs=test_seqs, n_frames=n_test),
        heldout=dict(frames_root=str(r_img), first_frame_dir=str(HELD / 'first_frame'), gt_folder=str(HELD / 'mot_gt'),
                     seqmap=str(HELD / 'seqmap.txt'), seqs=held, n_frames={s: n_train[s] for s in held}),
        train_all=dict(frames_root=str(r_img), labels_dir=str(r_lab), seqs=train_seqs, n_frames=n_train))
    (ROOT / 'manifest.json').write_text(json.dumps(man, indent=1))
    print(f'\nwrote {ROOT / "manifest.json"}')


if __name__ == '__main__':
    main()
