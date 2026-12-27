<#
mirror_partial.ps1 -- copy finished LTS-P pipeline outputs from D: to F: every 60 s (D: can be wiped by a desktop reset).
Use instead of gpu_guard.py when the pipeline runs on a machine WITHOUT the UAV-DETR training (nothing to protect,
only the copying is needed). Stops by itself 2 min after the last ltsp_pipeline.py process is gone.

  powershell -ExecutionPolicy Bypass -File F:\seminar\code\ltsp\mirror_partial.ps1
#>
$src = "D:\seminar_env\runs\ltsp"
$dst = "F:\seminar\submissions\partial"
$idle = 0
while ($true) {
    foreach ($tag in "test", "heldout") {
        $s = Join-Path $src "baseline_yolov12\$tag"
        if (Test-Path $s) {
            robocopy $s (Join-Path $dst "baseline_yolov12\$tag") *.txt /XO /R:1 /W:2 /NP /NJH /NJS /NFL /NDL | Out-Null
        }
    }
    robocopy $src $dst pipeline.log STATUS.txt baseline_test.log baseline_heldout.log /XO /R:1 /W:2 /NP /NJH /NJS /NFL /NDL | Out-Null
    if (Test-Path "$src\trackeval") { robocopy "$src\trackeval" "$dst\trackeval" *.json /XO /R:1 /W:2 /NP /NJH /NJS /NFL /NDL | Out-Null }
    $n = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'ltsp_pipeline' }).Count
    if ($n -eq 0) { $idle++ } else { $idle = 0 }
    if ($idle -ge 2) { break }
    Start-Sleep 60
}
"mirror stopped $(Get-Date)" | Out-File -Append -Encoding utf8 (Join-Path $dst "mirror.log")
