@echo off
rem Full UAV-DETR training on DUT-Anti-UAV (100 epochs, batch 8, 640, from scratch, seed 0).
rem   start_uavdetr_dut.cmd            -> new run
rem   start_uavdetr_dut.cmd resume     -> continue from last.pt (same settings, read from the checkpoint)
rem Output is APPENDED to D:\seminar_env\runs\dut\train.log. Weights: D:\seminar_env\runs\dut\uavdetr_b8_e100\weights\
set PYTHONNOUSERSITE=1
set YOLO_CONFIG_DIR=D:\seminar_env\yolo-config
set TORCH_HOME=D:\seminar_env\torch-cache
set TEMP=D:\seminar_env\tmp
set TMP=D:\seminar_env\tmp
set PYTHONUNBUFFERED=1
set PY=D:\seminar_env\envs\uavdetr\python.exe
set RUNNER=F:\seminar\code\run_uavdetr_dut.py
set LOG=D:\seminar_env\runs\dut\train.log
if not exist D:\seminar_env\runs\dut mkdir D:\seminar_env\runs\dut

echo. >> "%LOG%"
echo ===== %DATE% %TIME%  start_uavdetr_dut.cmd %1 ===== >> "%LOG%"
if /I "%1"=="resume" (
  "%PY%" "%RUNNER%" --resume D:\seminar_env\runs\dut\uavdetr_b8_e100\weights\last.pt --mem-cap-gib 15 >> "%LOG%" 2>&1
) else (
  "%PY%" "%RUNNER%" --epochs 100 --batch 8 --imgsz 640 --seed 0 --workers 4 --save-period 1 --mem-cap-gib 15 --project D:\seminar_env\runs\dut --name uavdetr_b8_e100 >> "%LOG%" 2>&1
)
echo ===== %DATE% %TIME%  exited with code %ERRORLEVEL% ===== >> "%LOG%"
