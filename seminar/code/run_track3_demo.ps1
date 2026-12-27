<#
run_track3_demo.ps1 -- run the README "Track 3" (multi-UAV MOT) demo, with and without ReID.

Uses the env built by setup_env.ps1 on D:\. Caches stay on D:\ (HF_HOME etc.),
outputs stay in the repo on F:\ (BoT-SORT\runs\detect, BoT-SORT\submit\track3\demo),
and the console log goes to F:\seminar\results\.

Usage:  powershell -ExecutionPolicy Bypass -File F:\seminar\code\run_track3_demo.ps1 [-NoReid] [-ReidOnly]
#>
param([string]$Root = "D:\seminar_env", [switch]$NoReid, [switch]$ReidOnly)

$ErrorActionPreference = "Stop"
$Py   = Join-Path $Root "envs\yolov12_botsort\python.exe"
$Bot  = "F:\seminar\code\YOLOv12-BoT-SORT-ReID\BoT-SORT"
$Res  = "F:\seminar\results"
New-Item -ItemType Directory -Force $Res | Out-Null

$env:PIP_CACHE_DIR   = Join-Path $Root "pip-cache"
$env:TEMP            = Join-Path $Root "tmp"
$env:TMP             = Join-Path $Root "tmp"
$env:HF_HOME         = Join-Path $Root "hf-cache"     # predict_track3.py re-downloads the ReID model via hf_hub_download
$env:TORCH_HOME      = Join-Path $Root "torch-cache"
$env:YOLO_CONFIG_DIR = Join-Path $Root "yolo-config"
$env:PYTHONNOUSERSITE = "1"
$env:PYTHONIOENCODING = "utf-8"                        # the script prints emoji; cp1255 console would crash

Set-Location $Bot   # README: "cd BoT-SORT/" -- the script uses relative paths
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"

$base = @("tools/predict_track3.py","--weights","./yolov12/weights/v1/MOT_yolov12n.pt","--source","../data/demo/MOT/",
          "--img-size","1600","--device","0","--track_buffer","60","--save_path_answer","./submit/track3/demo","--hide-labels-name")
$reid = @("--with-reid","--fast-reid-config","logs/sbs_S50/config.yaml","--fast-reid-weights","logs/sbs_S50/model_0016.pth")

$runs = @()
if (-not $ReidOnly) { $runs += ,@("noreid", $base) }
if (-not $NoReid)   { $runs += ,@("reid",   ($base + $reid)) }

foreach ($r in $runs) {
    $name, $argv = $r
    $log = Join-Path $Res "track3_demo_${name}_$stamp.log"
    Write-Host "`n=== Track 3 demo ($name) -> $log ===" -ForegroundColor Cyan
    Write-Host "> python $($argv -join ' ')"
    # Python logs info lines to stderr; in Windows PowerShell 5.1 + "Stop" those become terminating
    # errors. So: Continue during the call, stringify the lines, judge success by the exit code only.
    $ErrorActionPreference = "Continue"
    $t = Measure-Command { & $Py @argv 2>&1 | ForEach-Object {
            if ($_ -is [System.Management.Automation.ErrorRecord]) { $_.Exception.Message } else { "$_" }
        } | Tee-Object -FilePath $log | Out-Host }
    $code = $LASTEXITCODE
    $ErrorActionPreference = "Stop"
    Write-Host ("exit {0}, {1:N1} s" -f $code, $t.TotalSeconds)
    if ($code -ne 0) { throw "demo ($name) failed, see $log" }

    # Both runs write to the same repo folders -> keep a copy of each run's outputs in results\
    $out = Join-Path $Res "track3_demo_${name}_$stamp"
    New-Item -ItemType Directory -Force "$out\submit","$out\frames" | Out-Null
    Copy-Item "submit\track3\demo\*.txt" "$out\submit"
    Copy-Item "runs\detect\*" "$out\frames" -Recurse
    Write-Host "outputs copied to $out"
}
