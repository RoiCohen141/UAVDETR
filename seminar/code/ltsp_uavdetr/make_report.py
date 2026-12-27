"""STEP 6: results/ltsp_uavdetr/RESULTS.md. Every number is read from a file (named next to it), none is typed in by hand,
except the Codabench scores of the earlier submission (typed in by the student, marked as such)."""
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

RES = Path(r'F:\seminar\results\ltsp_uavdetr')
BAK = Path(r'F:\seminar\runs_ltsp_backup')


def js(p):
    return json.loads(Path(p).read_text())


ds, tm, fin, chk = (js(RES / f) for f in ('dataset_stats.json', 'timing_estimate.json', 'finish_summary.json', 'preproc_check_final.json'))
yolo = js(RES / 'heldout_yolov12n_noreid.json')
conf = fin['conf']
det = {c: js(RES / f'heldout_uavdetr_conf{c}.json') for c in (0.3, 0.4, 0.5)}
rows = list(csv.DictReader(open(BAK / 'timing.csv')))
ep, final = {}, None
for r in rows:  # a repeated epoch number = final validation of best.pt after training
    if r['epoch'] in ep:
        final = r
    else:
        ep[r['epoch']] = r
E = list(ep.values())
best = max(E, key=lambda r: 0.1 * float(r['mAP50']) + 0.9 * float(r['mAP50_95']))  # ultralytics fitness
mean_s = sum(float(r['epoch_total_s']) for r in E) / len(E)
z = Path(fin['zip'])
md5 = hashlib.md5(z.read_bytes()).hexdigest()
assert md5 == fin['md5'] and fin['verified']


def line(name, c):
    return f"| {name} | {c['HOTA']:.4f} | {c['DetA']:.4f} | {c['AssA']:.4f} | {c['IDSW']} | {c['MOTA']:.4f} | {c['IDF1']:.4f} |"


t, v = ds['splits']['train'], ds['splits']['val']
u, y = det[conf]['combined'], yolo['combined']
L = ['# UAV-DETR on LTS-P: results', '', f'Written {datetime.now():%Y-%m-%d %H:%M} by code/ltsp_uavdetr/make_report.py. Paths are relative to F:\\seminar unless given in full.', '',
     '## 1. Dataset', '', '| split | sequences | images | boxes | median box size (sqrt of area) |', '|---|---|---|---|---|',
     f"| train (every {ds['every']}th frame with a drone) | {t['sequences']} | {t['images']} | {t['boxes']} | {t['median_sqrt_area_px']} px |",
     f"| val (every {ds['val_every']}th frame, held-out sequences) | {v['sequences']} | {v['images']} | {v['boxes']} | {v['median_sqrt_area_px']} px |", '',
     'LTS-P train data only, no sequence in both splits. Source: `results\\ltsp_uavdetr\\dataset_stats.json`.', '',
     '## 2. Training', '',
     f'UAV-DETR from scratch (random init), nc=1, AdamW, lr 1e-4 (constant), batch 8, seed 0, imgsz 640, no AMP; as in the DUT reproduction. '
     f'**{len(E)} epochs, {mean_s:.0f} s per epoch on average** (hard-stop rule). Best epoch: **{best["epoch"]}** (used for the test).', '',
     '| epoch | time (s) | val mAP50 | val mAP50-95 |', '|---|---|---|---|']
L += [f"| {r['epoch']}{' (best)' if r is best else ''} | {float(r['epoch_total_s']):.0f} | {100 * float(r['mAP50']):.2f} | {100 * float(r['mAP50_95']):.2f} |" for r in E]
if final:
    L += [f"| best.pt, validated again after training | | {100 * float(final['mAP50']):.2f} | {100 * float(final['mAP50_95']):.2f} |"]
L += ['', 'Values in %. Source: `runs_ltsp_backup\\timing.csv`.', '',
      '## 3. Check: detect.py sees the same images as training/val', '',
      f"mAP50-95 on the same {chk['detect_py_all_boxes']['images']} val images with best.pt: ultralytics validator {100 * chk['validator']['mAP50_95']:.2f}, "
      f"from the boxes written by detect.py {100 * chk['detect_py_all_boxes']['mAP50_95']:.2f} (difference {chk['diff_points_all_boxes']:+.2f} points, limit 1.0): **{chk['result']}**. "
      'Both stretch 640x512 to 640x640 (no letterbox). Source: `results\\ltsp_uavdetr\\preproc_check_final.json`.', '',
      '## 4. Held-out sequences (19 LTS-P train sequences, BoT-SORT without ReID)', '',
      '| detector | HOTA | DetA | AssA | ID switches | MOTA | IDF1 |', '|---|---|---|---|---|---|---|']
L += [line(f'UAV-DETR, conf {c}{" (chosen)" if c == conf else ""}', d['combined']) for c, d in det.items()]
L += [line('YOLOv12n (ViA weights, 1600)', y), '',
      f'Sources: `results\\ltsp_uavdetr\\heldout_uavdetr_conf*.json`, `heldout_yolov12n_noreid.json` (all frames, TrackEval). Conf {conf} was chosen here by HOTA, never on test; it is the highest value tried, so a higher one might be better still.', '',
      'Read this table with care:',
      '- **YOLOv12n probably saw these sequences in training** (its training list is not published), so its numbers are optimistic.',
      '- UAV-DETR did not train on them, but best.pt and conf were chosen on them, and some share a scene with a train sequence '
      '(BB1_00 and BB1_01 show the same building). So its numbers are somewhat optimistic too.',
      '- Input size differs: 640 (UAV-DETR) vs 1600 (YOLOv12n).', '',
      '## 5. Test submission (98 sequences, no ReID)', '', '| | |', '|---|---|',
      f'| zip | `{z}` |', f'| MD5 | `{md5}` |', f"| size | {fin['bytes']} bytes |", f"| files | {fin['files']}, same names as baseline_yolov12.zip: {fin['same_names_as_baseline_zip']} |",
      f"| columns | {fin['columns']} |", f"| empty files | {len(fin['empty_files'])} |", f"| rows | {fin['rows']} |", f'| conf | {conf} |', '',
      'Source: `results\\ltsp_uavdetr\\finish_summary.json`. **Not uploaded**: the student uploads it to Codabench.', '',
      '## 6. Prediction vs result', '',
      '| metric (Codabench test) | YOLOv12n, no ReID* | predicted UAV-DETR | UAV-DETR result |', '|---|---|---|---|',
      '| DetA | 0.623 | 0.57 (0.52-0.62) | open: needs the Codabench upload |', '| AssA | 0.617 | 0.58 (0.53-0.63) | open |', '| HOTA | 0.614 | 0.57 (0.52-0.62) | open |', '',
      '*Typed in by the student, `presentation\\uavdetr_final_sources.md` line 23; no Codabench export on disk. Prediction: `results\\ltsp_uavdetr\\PREDICTION.md` (written before training).', '',
      f"What the held-out set already shows (not the test set): UAV-DETR minus YOLOv12n = HOTA {u['HOTA'] - y['HOTA']:+.4f}, DetA {u['DetA'] - y['DetA']:+.4f}, AssA {u['AssA'] - y['AssA']:+.4f}. "
      'The held-out numbers cannot confirm the prediction, because it was made for the test set.', '',
      '## 7. ReID version: not run', '',
      'No time before 13:30 (the YOLOv12n ReID run took 2.94 h, `results\\exp_reid.md`). There is also a concern about the ReID weights (`model_0016.pth`): they date from '
      'spring 2025, before the LTS-P train/test split existed, and were almost certainly trained on the original 200 Anti-UAV videos, from which the LTS-P test videos were taken. '
      'So they have probably seen test frames (`SUBMISSION_NOTES.md` section 4), and a ReID score would not be a clean result.', '']
(RES / 'RESULTS.md').write_text('\n'.join(L), encoding='utf-8')
print('\n'.join(L[L.index('## 4. Held-out sequences (19 LTS-P train sequences, BoT-SORT without ReID)'):]))
