# ReID vs no ReID, 2 held-out TRAIN sequences (TrackEval)

Written 2026-12-12 19:47:54 by code/queue_dec11.py (step 5). Same command as step 2 / baseline (ViA_yolov12n.pt, BoT-SORT, --img-size 1600, --track_buffer 60, --agnostic-nms); the only difference is --with-reid.

Sequences: BB1_00, BB2P_01. Sources: `trackeval_noreid.json`, `trackeval_reid.json` in this folder.

| run | sequence | HOTA | DetA | AssA | IDSW |
|---|---|---|---|---|---|
| noreid | BB1_00 | 0.5513 | 0.8056 | 0.3797 | 50 |
| noreid | BB2P_01 | 0.6285 | 0.7199 | 0.5489 | 17 |
| **noreid** | **combined** | **0.5754** | **0.7798** | **0.4265** | **67** |
| reid | BB1_00 | 0.5594 | 0.8061 | 0.3911 | 44 |
| reid | BB2P_01 | 0.6773 | 0.7230 | 0.6346 | 9 |
| **reid** | **combined** | **0.5967** | **0.7810** | **0.4579** | **53** |

Only 2 sequences: indicative, not a benchmark result.
