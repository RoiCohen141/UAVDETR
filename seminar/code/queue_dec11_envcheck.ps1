<#
queue_dec11_envcheck.ps1 -- added 2026-12-12. Called by queue_dec11_bootstrap.ps1 when the .dec11_ok markers are missing.

Why: after a reset this machine restores D: to an older image (seen 2026-12-12: everything written to D: on 12-11 was
gone, D:\seminar_env dated 29/11-01/12). The envs themselves come back intact, only the marker files are lost, so a
full rebuild (30-60 min) is not needed. This script checks each env against the freeze saved on 2026-12-11
(F:\seminar\results\env_dec11\<env>_freeze.txt):
  * python.exe runs, and every package line of the saved freeze is present with the same version (extra packages
    are allowed and listed);
  * uavdetr: torch imports and CUDA is available.
If both envs pass, the markers are written again and the script exits 0. Otherwise exit 1 (-> bootstrap rebuilds).
#>
$ErrorActionPreference = "Continue"
$allOk = $true
foreach ($e in 'uavdetr', 'yolov12_botsort') {
    $py = "D:\seminar_env\envs\$e\python.exe"
    $saved = "F:\seminar\results\env_dec11\${e}_freeze.txt"
    if (-not (Test-Path $py) -or -not (Test-Path $saved)) { Write-Output "$e : python or saved freeze missing"; $allOk = $false; continue }
    $want = @(Get-Content $saved | Where-Object { $_ -and -not $_.StartsWith('#') })
    $have = @(& $py -m pip freeze 2>$null)
    $missing = @($want | Where-Object { $have -notcontains $_ })
    $extra = @($have | Where-Object { $want -notcontains $_ })
    $ok = ($missing.Count -eq 0) -and ($have.Count -gt 0)
    if ($ok -and $e -eq 'uavdetr') {
        $cuda = (& $py -c "import torch; print(torch.cuda.is_available())" 2>$null | Select-Object -Last 1)
        if ("$cuda".Trim() -ne 'True') { $ok = $false; Write-Output "$e : torch/CUDA check failed ($cuda)" }
    }
    Write-Output ("$e : saved {0} packages, missing/different {1}, extra {2} -> {3}" -f $want.Count, $missing.Count, $extra.Count, $(if ($ok) { 'OK' } else { 'NOT OK' }))
    if ($missing.Count) { Write-Output ("  missing/different: " + ($missing -join ', ')) }
    if ($extra.Count) { Write-Output ("  extra (allowed): " + ($extra -join ', ')) }
    if (-not $ok) { $allOk = $false }
}
if ($allOk) {
    foreach ($e in 'uavdetr', 'yolov12_botsort') {
        Set-Content -Encoding utf8 "D:\seminar_env\envs\$e\.dec11_ok" "checked against env_dec11 freeze $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') by queue_dec11_envcheck.ps1"
    }
    exit 0
}
exit 1
