"""Score tracker txt files with the repo's TrackEval (HOTA, DetA, AssA + MOTA, IDF1), CPU only.

Expects the MOTChallenge folder layout that ltsp_prepare.py builds:
  <gt-folder>/<seq>/seqinfo.ini, <gt-folder>/<seq>/gt/gt.txt          (frame,id,x,y,w,h,conf,class,vis)
  <trackers-folder>/<tracker>/data/<seq>.txt                          (frame,id,x,y,w,h,conf,...)
  <seqmap>   : text file, first line 'name', then one sequence per line
Numbers are written as fractions (0.87 = 87 %, like the Codabench leaderboard). Output: <out-json>.
  D:\\seminar_env\\envs\\yolov12_botsort\\python.exe F:\\seminar\\code\\ltsp\\eval_trackeval.py ^
     --gt-folder ... --trackers-folder ... --tracker myrun --seqmap ... --out-json ...
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

# The repo's TrackEval copy still uses np.float / np.int (removed in numpy 1.24; the env pins numpy 1.26.4 for torch 2.2).
# Restore the old aliases (they were exactly the builtins) here instead of editing the repo's files.
for _name, _type in (('float', float), ('int', int), ('bool', bool)):
    if not hasattr(np, _name):
        setattr(np, _name, _type)

sys.path.insert(0, r'F:\seminar\code\YOLOv12-BoT-SORT-ReID\TrackEval')
import trackeval  # noqa: E402


def scalars(cls_res):
    h = cls_res['HOTA']
    return dict(HOTA=float(np.mean(h['HOTA'])), DetA=float(np.mean(h['DetA'])), AssA=float(np.mean(h['AssA'])),
                LocA=float(np.mean(h['LocA'])), MOTA=float(cls_res['CLEAR']['MOTA']),
                IDF1=float(cls_res['Identity']['IDF1']), IDSW=int(cls_res['CLEAR']['IDSW']),
                CLR_TP=int(cls_res['CLEAR']['CLR_TP']), CLR_FN=int(cls_res['CLEAR']['CLR_FN']),
                CLR_FP=int(cls_res['CLEAR']['CLR_FP']))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gt-folder', required=True)
    ap.add_argument('--trackers-folder', required=True)
    ap.add_argument('--tracker', required=True)
    ap.add_argument('--seqmap', required=True)
    ap.add_argument('--out-json', required=True)
    a = ap.parse_args()

    eval_cfg = trackeval.Evaluator.get_default_eval_config()
    eval_cfg.update(dict(USE_PARALLEL=False, PRINT_CONFIG=False, PRINT_RESULTS=True, PRINT_ONLY_COMBINED=True,
                         TIME_PROGRESS=False, PLOT_CURVES=False, OUTPUT_SUMMARY=True, OUTPUT_DETAILED=True,
                         OUTPUT_EMPTY_CLASSES=False, DISPLAY_LESS_PROGRESS=True))
    ds_cfg = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    ds_cfg.update(dict(GT_FOLDER=a.gt_folder, TRACKERS_FOLDER=a.trackers_folder, TRACKERS_TO_EVAL=[a.tracker],
                       BENCHMARK='LTSP', SPLIT_TO_EVAL='eval', SKIP_SPLIT_FOL=True, SEQMAP_FILE=a.seqmap,
                       DO_PREPROC=False, PRINT_CONFIG=False, OUTPUT_FOLDER=str(Path(a.trackers_folder) / a.tracker)))
    evaluator = trackeval.Evaluator(eval_cfg)
    dataset = trackeval.datasets.MotChallenge2DBox(ds_cfg)
    metrics = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(), trackeval.metrics.Identity()]
    res, _ = evaluator.evaluate([dataset], metrics)

    r = res['MotChallenge2DBox'][a.tracker]
    out = dict(tracker=a.tracker, combined=scalars(r['COMBINED_SEQ']['pedestrian']),
               per_seq={s: scalars(v['pedestrian']) for s, v in r.items() if s != 'COMBINED_SEQ'})
    Path(a.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_json).write_text(json.dumps(out, indent=1))
    c = out['combined']
    print(f"RESULT {a.tracker}: HOTA {c['HOTA']:.4f} | DetA {c['DetA']:.4f} | AssA {c['AssA']:.4f} | "
          f"MOTA {c['MOTA']:.4f} | IDF1 {c['IDF1']:.4f} | IDSW {c['IDSW']} | {len(out['per_seq'])} sequences")


if __name__ == '__main__':
    main()
