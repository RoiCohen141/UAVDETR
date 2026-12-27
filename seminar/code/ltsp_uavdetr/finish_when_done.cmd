@echo off
rem Waits for the end of the training, then runs STEP 5 (finish.py, restartable). Scheduled Task UAVDETR_LTSP_finish.
set PYTHONNOUSERSITE=1
set PYTHONUNBUFFERED=1
:wait
if exist F:\seminar\runs_ltsp_backup\TRAINING_DONE.txt goto run
ping -n 11 127.0.0.1 > nul
goto wait
:run
if not exist F:\seminar\runs_ltsp_backup\outputs mkdir F:\seminar\runs_ltsp_backup\outputs
D:\seminar_env\envs\uavdetr\python.exe -X utf8 F:\seminar\code\ltsp_uavdetr\finish.py >> F:\seminar\runs_ltsp_backup\outputs\finish.log 2>&1
