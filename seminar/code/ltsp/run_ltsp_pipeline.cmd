@echo off
rem Starts the LTS-P GPU pipeline (waits for the UAV-DETR training to finish first). Safe to start again at any time:
rem finished stages are skipped. Output: D:\seminar_env\runs\ltsp\pipeline_stdout.log (+ pipeline.log, STATUS.txt)
rem   manual start without waiting (GPU must be free):  run_ltsp_pipeline.cmd --no-wait [--stages A,B1,B2,A2]
set PYTHONNOUSERSITE=1
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
if not exist D:\seminar_env\runs\ltsp mkdir D:\seminar_env\runs\ltsp
"D:\seminar_env\envs\uavdetr\python.exe" -X utf8 F:\seminar\code\ltsp\ltsp_pipeline.py %* >> D:\seminar_env\runs\ltsp\pipeline_stdout.log 2>&1
