<#
queue_dec11_env.ps1 -- rebuild the two conda envs on D: after a machine reset (2026-12-11).

Same steps and versions as SETUP_NOTES.md / setup_uavdetr_env.ps1 / setup_env.ps1, with two differences:
  1. every pip install is constrained to the EXACT versions recorded before the reset
     (UAVDETR\requirements-lock.txt for uavdetr, code\environment.yml for yolov12_botsort),
     so the rebuilt envs match the ones the training and the baseline ran in;
  2. nothing on F: is overwritten: the freeze output goes to F:\seminar\results\env_dec11\ (new files),
     not to requirements-lock.txt / environment.yml.
Idempotent: an env with the marker file .dec11_ok is skipped.

  powershell -ExecutionPolicy Bypass -File F:\seminar\code\queue_dec11_env.ps1
#>
param([ValidateSet('conda','uavdetr','yolov12_botsort')][string]$Only)  # 2026-12-27: copy of queue_dec11_env.ps1, one part per call
$ErrorActionPreference = "Stop"
$ProgressPreference    = "SilentlyContinue"
$Root  = "D:\seminar_env"
$Conda = "D:\seminar_conda\miniconda3"
$CondaExe = Join-Path $Conda "Scripts\conda.exe"
$Out   = "F:\seminar\results\env_dec27_r2"
New-Item -ItemType Directory -Force $Out | Out-Null

foreach ($d in "pkgs","pip-cache","tmp","hf-cache","torch-cache","yolo-config","downloads","datasets","logs","envs") {
    New-Item -ItemType Directory -Force (Join-Path $Root $d) | Out-Null }
$env:CONDA_PKGS_DIRS = "$Root\pkgs_$Only"; $env:CONDA_ENVS_PATH = "$Root\envs"; $env:PIP_CACHE_DIR = "$Root\pip-cache"
$env:TEMP = "$Root\tmp"; $env:TMP = "$Root\tmp"; $env:HF_HOME = "$Root\hf-cache"; $env:TORCH_HOME = "$Root\torch-cache"
$env:YOLO_CONFIG_DIR = "$Root\yolo-config"; $env:PYTHONNOUSERSITE = "1"; $env:CONDA_CHANNEL_PRIORITY = "strict"

function Log($m) { Write-Host "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] [env] $m" }
function Run($exe, [string[]]$argv) {
    Log "> $exe $($argv -join ' ')"
    & $exe @argv
    if ($LASTEXITCODE -ne 0) { throw "FAILED (exit $LASTEXITCODE): $exe $($argv -join ' ')" }
}

# ---- Miniconda (outside D:\seminar_env, see setup_uavdetr_env.ps1 on pyvenv.cfg) ----
if (-not (Test-Path $CondaExe)) {
    $inst = "$Root\downloads\Miniconda3-latest-Windows-x86_64.exe"
    if (-not (Test-Path $inst)) { Log "download Miniconda"; Invoke-WebRequest "https://repo.anaconda.com/miniconda/Miniconda3-latest-Windows-x86_64.exe" -OutFile $inst }
    Log "install Miniconda -> $Conda"
    $p = Start-Process -FilePath $inst -Wait -PassThru -ArgumentList "/InstallationType=JustMe","/RegisterPython=0","/AddToPath=0","/NoRegistry=1","/NoShortcuts=1","/S","/D=$Conda"
    if ($p.ExitCode -ne 0 -or -not (Test-Path $CondaExe)) { throw "Miniconda install failed (exit $($p.ExitCode))" }
}

if ($Only -eq 'conda') { Log 'conda ready'; exit 0 }

# constraints file = only 'name==version' lines (drops '-e', '@ file://', comments)
function Write-Constraints($lines, $path, $extra) {
    $c = @($lines | ForEach-Object { $_.Trim() -replace '^-\s+','' } | Where-Object { $_ -match '^[A-Za-z0-9_.\-\[\]]+==[^\s@]+$' })
    ($c + $extra) | Set-Content $path
    Log "constraints: $($c.Count) pins -> $path"
}

# ---- 1. uavdetr (Python 3.10, torch 2.2.2+cu121) ----
$E1 = "$Root\envs\uavdetr"; $Py1 = "$E1\python.exe"
if ($Only -ne "uavdetr") { Log "uavdetr: other process" } elseif (-not (Test-Path "$E1\.dec11_ok")) {
    if (-not (Test-Path $Py1)) { Run $CondaExe @("create","-p",$E1,"python=3.10","pip","-c","conda-forge","--override-channels","-y") }
    $c1 = "$Root\tmp\uavdetr_constraints_dec11.txt"
    Write-Constraints (Get-Content F:\seminar\code\UAVDETR\requirements-lock.txt) $c1 @("gdown==6.5.2")
    $pip = @("-m","pip","install","--disable-pip-version-check","-c",$c1,"--extra-index-url","https://download.pytorch.org/whl/cu121")
    Run $Py1 ($pip + @("torch==2.2.2+cu121","torchvision==0.17.2+cu121"))
    Run $Py1 ($pip + @("-r","F:\seminar\code\UAVDETR\requirements.txt"))
    Run $Py1 ($pip + @("timm","einops","PyWavelets","dill","gdown"))
    Run $Py1 @("-c","import torch, torchvision, numpy, cv2, timm, pywt, thop, gdown, matplotlib; print('torch', torch.__version__, '| cuda', torch.version.cuda, '| gpu', torch.cuda.is_available(), torch.cuda.get_device_name(0)); print('numpy', numpy.__version__, '| timm', timm.__version__)")
    & $Py1 -m pip freeze --disable-pip-version-check | Set-Content "$Out\uavdetr_freeze.txt"
    Set-Content "$E1\.dec11_ok" (Get-Date -Format s)
    Log "uavdetr env OK"
} else { Log "uavdetr env already OK" }

# ---- 2. yolov12_botsort (Python 3.11, torch 2.2.2+cu121) ----
$E2 = "$Root\envs\yolov12_botsort"; $Py2 = "$E2\python.exe"; $Repo = "F:\seminar\code\YOLOv12-BoT-SORT-ReID"
if ($Only -ne "yolov12_botsort") { Log "yolov12_botsort: other process" } elseif (-not (Test-Path "$E2\.dec11_ok")) {
    if (-not (Test-Path $Py2)) { Run $CondaExe @("create","-p",$E2,"python=3.11","pip","-c","conda-forge","--override-channels","-y") }
    $c2 = "$Root\tmp\botsort_constraints_dec11.txt"
    $yml = Get-Content F:\seminar\code\environment.yml
    $pipStart = [array]::IndexOf(($yml | ForEach-Object { $_.Trim() }), "- pip:")
    Write-Constraints ($yml | Select-Object -Skip ($pipStart + 1)) $c2 @()
    $pip = @("-m","pip","install","--disable-pip-version-check","-c",$c2,"--extra-index-url","https://download.pytorch.org/whl/cu121")
    Run $Py2 ($pip + @("torch","torchvision","torchaudio"))
    Run $Py2 ($pip + @("-r","$Repo\BoT-SORT\yolov12\requirements_win.txt"))
    Run $Py2 ($pip + @("-r","$Repo\BoT-SORT\requirements.txt"))
    Run $Py2 ($pip + @("ultralytics","cython","faiss-cpu","seaborn","gdown"))
    & $Py2 @($pip + @("cython_bbox"))
    if ($LASTEXITCODE -ne 0) { Log "cython_bbox not built -> numpy fallback in tracker\matching.py (as before, see setup_env.ps1)" }
    Run $Py2 @("-c","import torch, torchvision, numpy, cv2, ultralytics, lap, faiss, huggingface_hub; print('torch', torch.__version__, '| gpu', torch.cuda.is_available(), '| numpy', numpy.__version__, '| ultralytics', ultralytics.__version__)")
    & $Py2 -m pip freeze --disable-pip-version-check | Set-Content "$Out\yolov12_botsort_freeze.txt"
    Set-Content "$E2\.dec11_ok" (Get-Date -Format s)
    Log "yolov12_botsort env OK"
} else { Log "yolov12_botsort env already OK" }
Log "envs ready"

