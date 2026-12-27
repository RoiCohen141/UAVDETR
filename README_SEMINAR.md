# UAV-DETR seminar project: how to run everything on the lab PC

Fork of [wd-sir/UAVDETR](https://github.com/wd-sir/UAVDETR). Two experiments:

1. **Reproduction** of UAV-DETR on DUT-Anti-UAV (RGB, detection).
2. **UAV-DETR on LTS-P** (thermal, many small drones), trained from scratch and combined with BoT-SORT for
   tracking on [Codabench 17900](https://www.codabench.org/competitions/17900/).

No weights and no data are in this repo. Every result has a source file in `seminar/results/`.

## Machine

Windows 11, NVIDIA RTX A4000 (16 GB), 12 cores / 24 threads. `D:` is large but **is wiped when the lab desktop resets**; `F:` is small
and survives. So environments, data and runs live on `D:`, and code, results and checkpoint backups on `F:\seminar`.
The scripts use these absolute paths.

| here in the repo | on the lab PC |
|---|---|
| repo root (UAV-DETR code) | `F:\seminar\code\UAVDETR` |
| `seminar/code/` | `F:\seminar\code\` |
| `seminar/results/` | `F:\seminar\results\` |

Also needed, next to `UAVDETR`: [YOLOv12-BoT-SORT-ReID](https://github.com/wish44165/YOLOv12-BoT-SORT-ReID) (tracker, TrackEval, baseline weights).

## 1. Environments (about 5-10 min, no admin)

```powershell
powershell -ExecutionPolicy Bypass -File F:\seminar\code\ltsp_uavdetr\env_r2_parallel.ps1
```

Builds `D:\seminar_env\envs\uavdetr` (Python 3.10) and `D:\seminar_env\envs\yolov12_botsort` (Python 3.11), both torch 2.2.2+cu121,
with pinned versions. Logs: `F:\seminar\results\env_dec27_r2\`.

## 2. LTS-P data (7.6 GB, MD5-checked)

```powershell
$d = 'F:\seminar\code\ltsp_uavdetr\download_r3.ps1'
# three terminals, one per file (never two downloads on the same file); each saves its log where the others look for it
powershell -ExecutionPolicy Bypass -File $d -Name BB2P_02_corrected.zip *> D:\seminar_env\logs\dl_BB2P.log
powershell -ExecutionPolicy Bypass -File $d -Name Test.zip  -Extract test
powershell -ExecutionPolicy Bypass -File $d -Name Train.zip -Extract train
D:\seminar_env\envs\uavdetr\python.exe -I -X utf8 F:\seminar\code\ltsp\ltsp_build.py      # manifest + held-out ground truth
```

## 3. Detection dataset

```powershell
D:\seminar_env\envs\uavdetr\python.exe -I -X utf8 F:\seminar\code\ltsp_uavdetr\build_dataset.py --every 9
```

83 train sequences, every 9th frame with at least one drone. Validation: every 10th frame of the 19 held-out sequences.
The script prints the counts and saves them in `F:\seminar\results\ltsp_uavdetr\dataset_stats.json`.

## 4. Training

Write the latest allowed end time (ISO format) to `F:\seminar\results\ltsp_uavdetr\HARD_STOP.txt`, then:

```powershell
powershell -ExecutionPolicy Bypass -File F:\seminar\code\ltsp_uavdetr\register_task.ps1
```

This starts a Scheduled Task that trains from scratch and resumes by itself after a crash. After every epoch the checkpoint is copied to
`F:\seminar\runs_ltsp_backup\`. After a PC reset: repeat steps 1-3, then run the same command; it continues from the last epoch.

## 5. Detection, tracking, scoring, submission zip

```powershell
D:\seminar_env\envs\uavdetr\python.exe -X utf8 F:\seminar\code\ltsp_uavdetr\finish.py
```

Picks the confidence threshold on the held-out sequences only, then builds and checks `F:\seminar\submissions\uavdetr_ltsp_noreid.zip`.
Uploading to Codabench is done by hand.

## 6. DUT-Anti-UAV reproduction

`seminar/code/prepare_dut_anti_uav.py` builds the dataset, `seminar/code/run_uavdetr_dut.py --epochs 100 --batch 8 --name uavdetr_b8_e100` trains,
`seminar/code/queue_dec11_dut_eval.py` evaluates. Results: `seminar/results/repro_final.md`.

## Results

- DUT reproduction: `seminar/results/repro_final.md`
- DUT test set evaluation: `seminar/results/dut_test_eval.md`; without duplicate images: `seminar/results/dut_test_dedup/eval_dedup.json`
- Tracker with perfect detections (ground-truth boxes): `seminar/results/gt_as_dets/RESULTS.md`
- ReID on the held-out sequences: `seminar/results/reid_heldout/RESULTS.md`
- UAV-DETR on LTS-P: `seminar/results/ltsp_uavdetr/RESULTS.md`; `PREDICTION.md` next to it was written before training
