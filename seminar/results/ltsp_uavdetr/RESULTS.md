# UAV-DETR on LTS-P: results

Written 2026-12-27 12:28 by code/ltsp_uavdetr/make_report.py. Paths are relative to F:\seminar unless given in full.

## 1. Dataset

| split | sequences | images | boxes | median box size (sqrt of area) |
|---|---|---|---|---|
| train (every 9th frame with a drone) | 83 | 6995 | 158089 | 7.93 px |
| val (every 10th frame, held-out sequences) | 19 | 1478 | 22106 | 7.19 px |

LTS-P train data only, no sequence in both splits. Source: `results\ltsp_uavdetr\dataset_stats.json`.

## 2. Training

UAV-DETR from scratch (random init), nc=1, AdamW, lr 1e-4 (constant), batch 8, seed 0, imgsz 640, no AMP; as in the DUT reproduction. **27 epochs, 942 s per epoch on average** (hard-stop rule). Best epoch: **13** (used for the test).

| epoch | time (s) | val mAP50 | val mAP50-95 |
|---|---|---|---|
| 1 | 944 | 21.94 | 6.58 |
| 2 | 938 | 69.60 | 24.91 |
| 3 | 938 | 82.35 | 35.70 |
| 4 | 1078 | 84.25 | 39.24 |
| 5 | 938 | 83.70 | 39.79 |
| 6 | 938 | 86.04 | 42.92 |
| 7 | 936 | 85.34 | 43.58 |
| 8 | 936 | 87.91 | 44.76 |
| 9 | 935 | 87.81 | 45.18 |
| 10 | 937 | 88.28 | 45.97 |
| 11 | 935 | 88.79 | 46.41 |
| 12 | 937 | 89.12 | 46.97 |
| 13 (best) | 938 | 89.41 | 47.37 |
| 14 | 938 | 88.69 | 47.12 |
| 15 | 934 | 89.16 | 47.20 |
| 16 | 937 | 89.35 | 47.13 |
| 17 | 936 | 89.39 | 47.05 |
| 18 | 937 | 89.21 | 46.75 |
| 19 | 935 | 89.25 | 46.74 |
| 20 | 937 | 89.30 | 46.81 |
| 21 | 936 | 89.40 | 46.83 |
| 22 | 935 | 89.41 | 46.88 |
| 23 | 934 | 89.68 | 46.92 |
| 24 | 936 | 89.76 | 46.98 |
| 25 | 936 | 89.87 | 47.04 |
| 26 | 937 | 89.89 | 47.17 |
| 27 | 935 | 89.95 | 47.26 |
| best.pt, validated again after training | | 89.41 | 47.36 |

Values in %. Source: `runs_ltsp_backup\timing.csv`.

## 3. Check: detect.py sees the same images as training/val

mAP50-95 on the same 1478 val images with best.pt: ultralytics validator 47.36, from the boxes written by detect.py 47.29 (difference -0.07 points, limit 1.0): **PASS**. Both stretch 640x512 to 640x640 (no letterbox). Source: `results\ltsp_uavdetr\preproc_check_final.json`.

## 4. Held-out sequences (19 LTS-P train sequences, BoT-SORT without ReID)

| detector | HOTA | DetA | AssA | ID switches | MOTA | IDF1 |
|---|---|---|---|---|---|---|
| UAV-DETR, conf 0.3 | 0.6183 | 0.6256 | 0.6192 | 1384 | 0.7464 | 0.7471 |
| UAV-DETR, conf 0.4 | 0.6241 | 0.6328 | 0.6236 | 1399 | 0.7606 | 0.7571 |
| UAV-DETR, conf 0.5 (chosen) | 0.6276 | 0.6428 | 0.6208 | 1065 | 0.7851 | 0.7657 |
| YOLOv12n (ViA weights, 1600) | 0.8048 | 0.8492 | 0.7649 | 579 | 0.9691 | 0.8791 |

Sources: `results\ltsp_uavdetr\heldout_uavdetr_conf*.json`, `heldout_yolov12n_noreid.json` (all frames, TrackEval). Conf 0.5 was chosen here by HOTA, never on test; it is the highest value tried, so a higher one might be better still.

Read this table with care:
- **YOLOv12n probably saw these sequences in training** (its training list is not published), so its numbers are optimistic.
- UAV-DETR did not train on them, but best.pt and conf were chosen on them, and some share a scene with a train sequence (BB1_00 and BB1_01 show the same building). So its numbers are somewhat optimistic too.
- Input size differs: 640 (UAV-DETR) vs 1600 (YOLOv12n).

## 5. Test submission (98 sequences, no ReID)

| | |
|---|---|
| zip | `F:\seminar\submissions\uavdetr_ltsp_noreid.zip` |
| MD5 | `5c944c597d76d790a80f582734c21262` |
| size | 16056424 bytes |
| files | 98, same names as baseline_yolov12.zip: True |
| columns | [9] |
| empty files | 0 |
| rows | 1434283 |
| conf | 0.5 |

Source: `results\ltsp_uavdetr\finish_summary.json`. **Not uploaded**: the student uploads it to Codabench.

## 6. Prediction vs result

| metric (Codabench test) | YOLOv12n, no ReID* | predicted UAV-DETR | UAV-DETR result |
|---|---|---|---|
| DetA | 0.623 | 0.57 (0.52-0.62) | open: needs the Codabench upload |
| AssA | 0.617 | 0.58 (0.53-0.63) | open |
| HOTA | 0.614 | 0.57 (0.52-0.62) | open |

*Typed in by the student, `presentation\uavdetr_final_sources.md` line 23; no Codabench export on disk. Prediction: `results\ltsp_uavdetr\PREDICTION.md` (written before training).

What the held-out set already shows (not the test set): UAV-DETR minus YOLOv12n = HOTA -0.1772, DetA -0.2064, AssA -0.1441. The held-out numbers cannot confirm the prediction, because it was made for the test set.

## 7. ReID version: not run

No time before 13:30 (the YOLOv12n ReID run took 2.94 h, `results\exp_reid.md`). There is also a concern about the ReID weights (`model_0016.pth`): they date from spring 2025, before the LTS-P train/test split existed, and were almost certainly trained on the original 200 Anti-UAV videos, from which the LTS-P test videos were taken. So they have probably seen test frames (`SUBMISSION_NOTES.md` section 4), and a ReID score would not be a clean result.
