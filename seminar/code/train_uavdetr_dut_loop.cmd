@echo off
rem Self-healing launcher for the full UAV-DETR run on DUT-Anti-UAV (100 epochs, batch 8, 640, from scratch, seed 0).
rem   * no last.pt yet  -> fresh start;   last.pt exists -> resume (settings come from the checkpoint)
rem   * if python exits with an error, wait 60 s and resume again (max 10 attempts)
rem   * writes TRAINING_DONE.txt when python exits 0, TRAINING_GAVE_UP.txt after 10 failed attempts
rem Log (appended): D:\seminar_env\runs\dut\train.log   Weights: D:\seminar_env\runs\dut\uavdetr_b8_e100\weights\
rem   * after every epoch the runner copies last.pt, best.pt, results.csv, timing.csv, train.log to F:\seminar\runs_backup
rem   * D: wiped (lab desktop reset)? rebuild env + dataset, then this script restores the backup into D: and resumes
setlocal enabledelayedexpansion
set PYTHONNOUSERSITE=1
set YOLO_CONFIG_DIR=D:\seminar_env\yolo-config
set TORCH_HOME=D:\seminar_env\torch-cache
set TEMP=D:\seminar_env\tmp
set TMP=D:\seminar_env\tmp
set PYTHONUNBUFFERED=1
set PY=D:\seminar_env\envs\uavdetr\python.exe
set RUNNER=F:\seminar\code\run_uavdetr_dut.py
set LOG=D:\seminar_env\runs\dut\train.log
set RUN=D:\seminar_env\runs\dut\uavdetr_b8_e100
set LAST=%RUN%\weights\last.pt
set BAK=F:\seminar\runs_backup
if not exist D:\seminar_env\runs\dut mkdir D:\seminar_env\runs\dut
if not exist "%RUN%" mkdir "%RUN%"
if exist "%RUN%\TRAINING_DONE.txt" goto :eof
if not exist "%PY%" (
  echo ===== %DATE% %TIME%  env missing: run setup_uavdetr_env.ps1 and prepare_dut_anti_uav.py first ===== >> "%LOG%"
  exit /b 2
)

rem D: wiped by a desktop reset? -> put the F: backup back in place, then resume normally from D:
if not exist "%LAST%" if exist "%BAK%\last.pt" (
  if not exist "%RUN%\weights" mkdir "%RUN%\weights"
  copy /y "%BAK%\last.pt" "%LAST%" > nul
  if exist "%BAK%\best.pt" copy /y "%BAK%\best.pt" "%RUN%\weights\best.pt" > nul
  if exist "%BAK%\results.csv" copy /y "%BAK%\results.csv" "%RUN%\results.csv" > nul
  if exist "%BAK%\timing.csv" copy /y "%BAK%\timing.csv" "%RUN%\timing.csv" > nul
  if not exist "%LOG%" if exist "%BAK%\train.log" copy /y "%BAK%\train.log" "%LOG%" > nul
  echo. >> "%LOG%"
  echo ===== %DATE% %TIME%  RESTORED last.pt/best.pt/csv from %BAK% ===== >> "%LOG%"
)

set TRIES=0
:again
set /a TRIES+=1
echo. >> "%LOG%"
if exist "%LAST%" (
  echo ===== %DATE% %TIME%  attempt !TRIES!: RESUME from last.pt ===== >> "%LOG%"
  "%PY%" "%RUNNER%" --resume "%LAST%" --mem-cap-gib 15 >> "%LOG%" 2>&1
) else (
  echo ===== %DATE% %TIME%  attempt !TRIES!: FRESH start ===== >> "%LOG%"
  "%PY%" "%RUNNER%" --epochs 100 --batch 8 --imgsz 640 --seed 0 --workers 4 --save-period 1 --mem-cap-gib 15 --project D:\seminar_env\runs\dut --name uavdetr_b8_e100 >> "%LOG%" 2>&1
)
set RC=!ERRORLEVEL!
echo ===== %DATE% %TIME%  python exited with code !RC! ===== >> "%LOG%"
if "!RC!"=="0" (
  echo finished %DATE% %TIME% > "%RUN%\TRAINING_DONE.txt"
  goto :eof
)
if !TRIES! GEQ 10 (
  echo gave up %DATE% %TIME% after !TRIES! attempts > "%RUN%\TRAINING_GAVE_UP.txt"
  goto :eof
)
ping -n 61 127.0.0.1 > nul
goto :again
