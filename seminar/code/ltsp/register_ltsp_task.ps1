<#
register_ltsp_task.ps1 -- (re)create and optionally start the user Scheduled Task that runs the LTS-P pipeline detached.

Needed after every Horizon profile reset (it deletes the user's Scheduled Tasks). Same pattern as register_training_task.ps1,
but WITHOUT the at-logon trigger: the pipeline should only run when started on purpose (GPU must be free).
  powershell -ExecutionPolicy Bypass -File F:\seminar\code\ltsp\register_ltsp_task.ps1 -Stages A -Start

Task: LTSP_pipeline -> conhost --headless cmd /c run_ltsp_pipeline.cmd --no-wait --stages <Stages>
The pipeline skips finished sequences/stages, so starting it again is safe. Output: D:\seminar_env\runs\ltsp\.
#>
param([string]$Stages = "A", [string]$ExtraArgs = "", [switch]$Start)
# -ExtraArgs is appended to the pipeline command line, e.g. -ExtraArgs "--base-imgsz 1280" (2026-12-01)
$ErrorActionPreference = "Stop"
$name = "LTSP_pipeline"
$user = "$env:USERDOMAIN\$env:USERNAME"

$action   = New-ScheduledTaskAction -Execute "$env:SystemRoot\System32\conhost.exe" `
            -Argument "--headless cmd.exe /c `"F:\seminar\code\ltsp\run_ltsp_pipeline.cmd --no-wait --stages $Stages $ExtraArgs`"" `
            -WorkingDirectory "F:\seminar"
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartInterval (New-TimeSpan -Minutes 2) `
            -RestartCount 5 -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited

Register-ScheduledTask -TaskName $name -Action $action -Settings $settings -Principal $principal -Force | Out-Null
Get-ScheduledTask $name | Select-Object TaskName, State | Format-Table
if ($Start) { Start-ScheduledTask -TaskName $name; Start-Sleep 5; Get-ScheduledTask $name | Select-Object TaskName, State | Format-Table }
