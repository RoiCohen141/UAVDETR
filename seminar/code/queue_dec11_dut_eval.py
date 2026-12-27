"""Evaluate a UAV-DETR checkpoint on a DUT-Anti-UAV split with the repo's own validator (queue_dec11.py steps 1 and 4).

  python queue_dec11_dut_eval.py --weights F:\\seminar\\runs_backup\\best.pt --split test --out-json <json>
Prints the full validator output; writes P, R, mAP50, mAP50-95 (+ checkpoint epoch) to --out-json.
The checkpoint is only read, never written.
"""
import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('--weights', required=True)
ap.add_argument('--split', default='test')
ap.add_argument('--imgsz', type=int, default=640)
ap.add_argument('--batch', type=int, default=16)
ap.add_argument('--name', default='eval')
ap.add_argument('--out-json', required=True)
ap.add_argument('--repo', default=r'F:\seminar\code\UAVDETR')
A = ap.parse_args()

REPO = Path(A.repo)
sys.path.insert(0, str(REPO))
os.chdir(REPO)
os.environ.setdefault('YOLO_CONFIG_DIR', r'D:\seminar_env\yolo-config')
warnings.filterwarnings('ignore')

import torch  # noqa: E402
import ultralytics  # noqa: E402
from ultralytics import RTDETR  # noqa: E402


def main():
    print(f'ultralytics {ultralytics.__version__} from {ultralytics.__file__}', flush=True)
    ck = torch.load(A.weights, map_location='cpu', weights_only=False)
    ck_epoch = ck.get('epoch')
    print(f'checkpoint {A.weights}: epoch field = {ck_epoch} (0-based; -1 = final stripped checkpoint), '
          f'best_fitness = {ck.get("best_fitness")}, date = {ck.get("date")}', flush=True)
    del ck
    t = time.time()
    model = RTDETR(A.weights)
    m = model.val(data='datasets/dut_anti_uav.yaml', split=A.split, imgsz=A.imgsz, batch=A.batch, plots=False,
                  save_json=False, project=r'D:\seminar_env\runs\dut_eval', name=A.name, exist_ok=True)
    r = m.results_dict
    out = dict(weights=A.weights, split=A.split, imgsz=A.imgsz, batch=A.batch, ckpt_epoch_field=ck_epoch,
               P=r['metrics/precision(B)'], R=r['metrics/recall(B)'], mAP50=r['metrics/mAP50(B)'],
               mAP50_95=r['metrics/mAP50-95(B)'], seconds=round(time.time() - t, 1),
               finished=time.strftime('%Y-%m-%d %H:%M:%S'))
    Path(A.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(A.out_json).write_text(json.dumps(out, indent=1))
    print('RESULT ' + json.dumps(out), flush=True)


if __name__ == '__main__':
    main()
