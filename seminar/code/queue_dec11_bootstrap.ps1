<#
queue_dec11_bootstrap.ps1 -- runs DETACHED (started by queue_dec11_launch.ps1 via WMI, parent = WmiPrvSE, so closing
Claude Code or the console does not stop it): 1. rebuild the envs if missing  2. run queue_dec11.py.
Logs: F:\seminar\results\queue_logs\bootstrap.log, queue_console.log
#>
$ErrorActionPreference = "Continue"
$Logs = "F:\seminar\results\queue_logs"; New-Item -ItemType Directory -Force $Logs | Out-Null
$Status = "F:\seminar\results\queue_status.md"
function Add-Status($step, $state, $out, $note) {
    if (-not (Test-Path $Status)) {
        "# queue_dec11 status (append-only; newest row at the bottom)`n`n| time | step | state | output | error / note |`n|---|---|---|---|---|" |
            Set-Content -Encoding utf8 $Status }
    "| $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') | $step | $state | $out | $note |" | Add-Content -Encoding utf8 $Status
}
$ok1 = Test-Path "D:\seminar_env\envs\uavdetr\.dec11_ok"; $ok2 = Test-Path "D:\seminar_env\envs\yolov12_botsort\.dec11_ok"
if (-not ($ok1 -and $ok2)) {
    # 2026-12-12: a reset restores D: to an older image; the envs survive but the markers do not -> check first
    $chk = & powershell -NoProfile -ExecutionPolicy Bypass -File F:\seminar\code\queue_dec11_envcheck.ps1 2>&1
    $chk | Add-Content -Encoding utf8 "$Logs\env_check.log"
    if ($LASTEXITCODE -eq 0) {
        Add-Status "env" "present, matches env_dec11 freeze (no rebuild)" "results\queue_logs\env_check.log" "markers were missing (D: restored after reset)"
        $ok1 = $true; $ok2 = $true
    }
}
if (-not ($ok1 -and $ok2)) {
    Add-Status "env" "rebuild started" "D:\seminar_env\envs" "machine was reset; steps of SETUP_NOTES.md, exact versions (code\queue_dec11_env.ps1), ETA ~30-60 min"
    & cmd /c "powershell -NoProfile -ExecutionPolicy Bypass -File F:\seminar\code\queue_dec11_env.ps1 >> $Logs\env_rebuild.log 2>&1"
    $ok1 = Test-Path "D:\seminar_env\envs\uavdetr\.dec11_ok"; $ok2 = Test-Path "D:\seminar_env\envs\yolov12_botsort\.dec11_ok"
    if (-not ($ok1 -and $ok2)) { Add-Status "env" "FAILED" "results\queue_logs\env_rebuild.log" "uavdetr ok=$ok1, yolov12_botsort ok=$ok2; queue not started"; exit 1 }
    Add-Status "env" "done" "results\env_dec11\*_freeze.txt" ""
}
& cmd /c "D:\seminar_env\envs\uavdetr\python.exe -u F:\seminar\code\queue_dec11.py >> $Logs\queue_console.log 2>&1"
