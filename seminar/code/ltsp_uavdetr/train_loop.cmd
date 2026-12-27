@echo off
rem UAV-DETR on LTS-P: fresh start, or resume from last.pt (D:, else the F: backup). Up to 6 attempts.
rem Started by the Scheduled Task UAVDETR_LTSP_training (register_task.ps1), so it does not depend on the Claude session.
setlocal enabledelayedexpansion
set PYTHONNOUSERSITE=1
set PYTHONUNBUFFERED=1
set PYTHONIOENCODING=utf-8
set YOLO_CONFIG_DIR=D:\seminar_env\yolo-config
set TORCH_HOME=D:\seminar_env\torch-cache
set TEMP=D:\seminar_env\tmp
set TMP=D:\seminar_env\tmp
set PY=D:\seminar_env\envs\uavdetr\python.exe
set RUN=D:\seminar_env\runs\ltsp_uavdetr\uavdetr_ltsp
set LAST=%RUN%\weights\last.pt
set BAK=F:\seminar\runs_ltsp_backup
set LOG=D:\seminar_env\runs\ltsp_uavdetr\train.log
if not exist "%RUN%\weights" mkdir "%RUN%\weights"
if exist "%BAK%\TRAINING_DONE.txt" goto :eof
if not exist "%LAST%" if exist "%BAK%\last.pt" (
  copy /y "%BAK%\last.pt" "%LAST%" > nul
  copy /y "%BAK%\best.pt" "%RUN%\weights\best.pt" > nul
  copy /y "%BAK%\results.csv" "%RUN%\results.csv" > nul
  copy /y "%BAK%\timing.csv" "%RUN%\timing.csv" > nul
)
set TRIES=0
:again
set /a TRIES+=1
if exist "%LAST%" (
  echo ===== %DATE% !TIME! attempt !TRIES!: RESUME ===== >> "%LOG%"
  "%PY%" -X utf8 F:\seminar\code\ltsp_uavdetr\train_ltsp.py --resume "%LAST%" >> "%LOG%" 2>&1
) else (
  echo ===== %DATE% !TIME! attempt !TRIES!: FRESH ===== >> "%LOG%"
  "%PY%" -X utf8 F:\seminar\code\ltsp_uavdetr\train_ltsp.py >> "%LOG%" 2>&1
)
echo ===== %DATE% !TIME! exit code !ERRORLEVEL! ===== >> "%LOG%"
if exist "%BAK%\TRAINING_DONE.txt" goto :eof
if !TRIES! GEQ 6 goto :eof
ping -n 21 127.0.0.1 > nul
goto :again
