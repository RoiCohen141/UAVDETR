# PREDICTION -- UAV-DETR on LTS-P (written BEFORE training)

Written: 2026-12-27 04:29:39 (no training step has run yet; see the first line of train.log for the training start)

Model: UAV-DETR, random init, trained only on 83 LTS-P train sequences at imgsz 640, about 15-25 epochs (time limit). Tracker: BoT-SORT without ReID, same settings as our 0.614 submission.
Reference: YOLOv12n (ViA weights, imgsz 1600), no ReID, Codabench: HOTA 0.614, DetA 0.623, AssA 0.617
(source: presentation\uavdetr_final_sources.md line 23, typed in by the student; no Codabench export on disk).

| metric on Codabench | YOLOv12n | predicted UAV-DETR | reason |
|---|---|---|---|
| DetA | 0.623 | **0.57** (0.52-0.62) | Input is 640 instead of 1600, so a 9.6x7 px drone stays that small; short training from scratch gives looser boxes, and DetA is averaged over strict IoU thresholds. |
| AssA | 0.617 | **0.58** (0.53-0.63) | Same tracker, no ReID: association depends on IoU between frames, so missed or jittery tiny boxes break tracks. |
| HOTA | 0.614 | **0.57** (0.52-0.62) | HOTA is about sqrt(DetA x AssA), so it follows both. |

Overall: **UAV-DETR is expected to be a few points below YOLOv12n**, not above it.

What would prove this wrong: UAV-DETR HOTA >= 0.614 on Codabench.
Confounds (not a clean model-vs-model test): input size 640 vs 1600, training length, and training data
(the exact training videos of the ViA weights are unknown).
