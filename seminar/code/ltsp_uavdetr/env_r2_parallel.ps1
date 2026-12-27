# 2026-12-27: Miniconda first, then both envs in parallel. Logs: F:\seminar\results\env_dec27\*.log
$o = 'F:\seminar\results\env_dec27_r2'; New-Item -ItemType Directory -Force $o | Out-Null
$ps = '-NoProfile -ExecutionPolicy Bypass -File F:\seminar\code\ltsp_uavdetr\env_r2.ps1 -Only '
$c = Start-Process powershell "${ps}conda" -Wait -PassThru -NoNewWindow -RedirectStandardOutput "$o\conda.log" -RedirectStandardError "$o\conda.err.log"
if (-not (Test-Path 'D:\seminar_conda\miniconda3\Scripts\conda.exe')) { Get-Content "$o\conda.log","$o\conda.err.log" -Tail 20; exit 1 }
$p = foreach ($e in 'uavdetr','yolov12_botsort') { Start-Process powershell "$ps$e" -PassThru -NoNewWindow -RedirectStandardOutput "$o\$e.log" -RedirectStandardError "$o\$e.err.log" }
$p | Wait-Process
$bad = 0
foreach ($e in 'uavdetr','yolov12_botsort') {
  $ok = Test-Path "D:\seminar_env\envs\$e\.dec11_ok"
  "$e ok=$ok"; Get-Content "$o\$e.log" -Tail 4
  if ($ok) { $d = Compare-Object (Get-Content "F:\seminar\results\env_dec11\${e}_freeze.txt") (Get-Content "$o\${e}_freeze.txt"); "differences from the Dec 11 freeze: $(@($d).Count)"; $d | Format-Table | Out-String }
  else { $bad = 1; Get-Content "$o\$e.err.log" -Tail 15 }
}
exit $bad

