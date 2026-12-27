<#
register_training_task.ps1 -- (re)create the user Scheduled Task that runs the UAV-DETR training detached.

Needed after every Horizon desktop reset (the reset deletes the user's Scheduled Tasks along with D: and the profile).
  powershell -ExecutionPolicy Bypass -File F:\seminar\code\register_training_task.ps1          # register only
  powershell -ExecutionPolicy Bypass -File F:\seminar\code\register_training_task.ps1 -Start   # register + start now

Task: UAVDETR_DUT_training -> conhost --headless cmd /c F:\seminar\code\train_uavdetr_dut_loop.cmd
  hidden console, no time limit, restart every 2 min (max 20) if it fails, also starts at logon; no admin needed.
The launcher itself resumes from D: last.pt, or restores F:\seminar\runs_backup\last.pt if D: was wiped.
#>
param([switch]$Start)
$ErrorActionPreference = "Stop"
$name = "UAVDETR_DUT_training"
$user = "$env:USERDOMAIN\$env:USERNAME"

$action   = New-ScheduledTaskAction -Execute "$env:SystemRoot\System32\conhost.exe" `
            -Argument '--headless cmd.exe /c "F:\seminar\code\train_uavdetr_dut_loop.cmd"' -WorkingDirectory "F:\seminar\code"
$trigger  = New-ScheduledTaskTrigger -AtLogOn -User $user
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartInterval (New-TimeSpan -Minutes 2) `
            -RestartCount 20 -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable -MultipleInstances IgnoreNew
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited

Register-ScheduledTask -TaskName $name -Action $action -Trigger $trigger -Settings $settings -Principal $principal -Force | Out-Null
Get-ScheduledTask $name | Select-Object TaskName, State | Format-Table
if ($Start) { Start-ScheduledTask -TaskName $name; Start-Sleep 3; Get-ScheduledTask $name | Select-Object TaskName, State | Format-Table }
