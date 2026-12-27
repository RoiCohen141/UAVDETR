# (Re)create + start the user Scheduled Task UAVDETR_LTSP_training -> train_loop.cmd (resumes by itself; no admin needed).
$ErrorActionPreference = "Stop"
$name = "UAVDETR_LTSP_training"
$action = New-ScheduledTaskAction -Execute "$env:SystemRoot\System32\conhost.exe" -Argument '--headless cmd.exe /c "F:\seminar\code\ltsp_uavdetr\train_loop.cmd"' -WorkingDirectory "F:\seminar"
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew
$principal = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType Interactive -RunLevel Limited
Register-ScheduledTask -TaskName $name -Action $action -Settings $settings -Principal $principal -Force | Out-Null
Start-ScheduledTask -TaskName $name; Start-Sleep 3
Get-ScheduledTask $name | Select-Object TaskName, State | Format-Table
