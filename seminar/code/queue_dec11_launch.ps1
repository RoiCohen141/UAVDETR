<#
queue_dec11_launch.ps1 -- called by F:\seminar\RESUME_QUEUE.bat.
  * if the queue (or one of its GPU jobs) is already running: says so, writes a status line, starts nothing;
  * otherwise starts queue_dec11_bootstrap.ps1 DETACHED (WMI Win32_Process.Create: its parent is WmiPrvSE, not this
    console, so it keeps running after this window / Claude Code is closed). The bootstrap rebuilds the envs per
    SETUP_NOTES.md if they are missing, then runs queue_dec11.py, which resumes every step from its last checkpoint.
#>
$Status = "F:\seminar\results\queue_status.md"
function Add-Status($step, $state, $out, $note) {
    if (-not (Test-Path $Status)) {
        "# queue_dec11 status (append-only; newest row at the bottom)`n`n| time | step | state | output | error / note |`n|---|---|---|---|---|" |
            Set-Content -Encoding utf8 $Status }
    "| $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') | $step | $state | $out | $note |" | Add-Content -Encoding utf8 $Status
}

$pattern = 'queue_dec11(\.py|_bootstrap|_train|_dut_eval|_env|_gt)|predict_track3'
$running = @(Get-CimInstance Win32_Process | Where-Object {
    $_.ProcessId -ne $PID -and $_.CommandLine -and $_.CommandLine -match $pattern -and $_.CommandLine -notmatch 'queue_dec11_launch' })
if ($running.Count -gt 0) {
    Write-Host "The queue is ALREADY RUNNING -- nothing started:" -ForegroundColor Yellow
    $running | ForEach-Object { $c = $_.CommandLine -replace '\s+', ' '; Write-Host ("  pid {0}: {1}" -f $_.ProcessId, $c.Substring(0, [Math]::Min(150, $c.Length))) }
    Add-Status "RESUME_QUEUE.bat" "already running, NOT started again" "" ("pids " + (($running | ForEach-Object ProcessId) -join ','))
    exit 0
}

$envOk = (Test-Path "D:\seminar_env\envs\uavdetr\.dec11_ok") -and (Test-Path "D:\seminar_env\envs\yolov12_botsort\.dec11_ok")
Write-Host ("Environment: " + $(if ($envOk) { "present" } else { "markers missing -> checked against the saved freeze; rebuilt (30-60 min) only if it differs" }))
$cmd = 'powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File "F:\seminar\code\queue_dec11_bootstrap.ps1"'
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $cmd; CurrentDirectory = 'F:\seminar\code' }
if ($r.ReturnValue -ne 0) {
    Add-Status "RESUME_QUEUE.bat" "FAILED to start" "" "Win32_Process.Create returned $($r.ReturnValue)"
    Write-Host "FAILED to start (code $($r.ReturnValue))" -ForegroundColor Red; exit 1
}
Add-Status "RESUME_QUEUE.bat" "queue (re)started" "pid $($r.ProcessId)" ("env " + $(if ($envOk) { "present" } else { "markers missing -> freeze check (rebuild only if different)" }) + "; every step resumes from its last checkpoint; step 4 from runs_backup_resume\last.pt")
Write-Host "Queue started (pid $($r.ProcessId)). Progress: F:\seminar\results\queue_status.md" -ForegroundColor Green
