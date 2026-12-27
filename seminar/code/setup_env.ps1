<#
setup_env.ps1 -- rebuild the YOLOv12-BoT-SORT-ReID environment on D:\ from scratch.

Seminar rule: only project files live on F:\seminar (a 5 GB network share).
Everything heavy lives under D:\seminar_env (local disk):

  D:\seminar_env\miniconda3            Miniconda (current user only, no admin, not on PATH)
  D:\seminar_env\envs\yolov12_botsort  the conda env (Python 3.11, torch 2.2.2+cu121)
  D:\seminar_env\pkgs                  conda package cache   (CONDA_PKGS_DIRS)
  D:\seminar_env\pip-cache             pip cache             (PIP_CACHE_DIR)
  D:\seminar_env\tmp                   TEMP/TMP during install and builds
  D:\seminar_env\hf-cache              Hugging Face cache    (HF_HOME) - predict_track3.py downloads the ReID model
  D:\seminar_env\datasets              large datasets (Anti-UAV, MultiUAV ...)

Usage (normal PowerShell, no admin):
  powershell -ExecutionPolicy Bypass -File F:\seminar\code\setup_env.ps1            # build / repair
  powershell -ExecutionPolicy Bypass -File F:\seminar\code\setup_env.ps1 -Clean     # delete env first, rebuild

Install order follows the repo README (Quickstart -> Installation), adapted for Windows.
At the end the exact package list is written to F:\seminar\code\environment.yml.
#>
param(
    [string]$Root = "D:\seminar_env",
    [string]$Repo = "F:\seminar\code\YOLOv12-BoT-SORT-ReID",
    [switch]$Clean,
    [switch]$ExportOnly,   # only re-write environment.yml from the existing env
    # Miniconda OUTSIDE $Root: a stray venv's pyvenv.cfg in D:\seminar_env hijacks a base install in
    # D:\seminar_env\miniconda3 ("No module named 'conda'", problems.md 2026-11-29). Same folder as setup_uavdetr_env.ps1.
    [string]$Conda = "D:\seminar_conda\miniconda3"
)

$ErrorActionPreference = "Stop"
$ProgressPreference    = "SilentlyContinue"   # makes Invoke-WebRequest much faster

$EnvDir = Join-Path $Root "envs\yolov12_botsort"
$Py     = Join-Path $EnvDir "python.exe"
$CondaExe = Join-Path $Conda "Scripts\conda.exe"

# ---- 0. Keep every cache / temp dir on D: (process scope only, nothing written to C:) ----
$dirs = "pkgs","pip-cache","tmp","hf-cache","torch-cache","yolo-config","downloads","datasets","logs","envs"
foreach ($d in $dirs) { New-Item -ItemType Directory -Force (Join-Path $Root $d) | Out-Null }
$env:CONDA_PKGS_DIRS = Join-Path $Root "pkgs"
$env:CONDA_ENVS_PATH = Join-Path $Root "envs"
$env:PIP_CACHE_DIR   = Join-Path $Root "pip-cache"
$env:TEMP            = Join-Path $Root "tmp"
$env:TMP             = Join-Path $Root "tmp"
$env:HF_HOME         = Join-Path $Root "hf-cache"
$env:TORCH_HOME      = Join-Path $Root "torch-cache"
$env:YOLO_CONFIG_DIR = Join-Path $Root "yolo-config"
$env:PYTHONNOUSERSITE = "1"     # ignore any packages in %APPDATA%\Python
$env:CONDA_CHANNEL_PRIORITY = "strict"

function Step($msg) { Write-Host "`n=== $msg ===" -ForegroundColor Cyan }
function Run($exe, [string[]]$argv) {
    Write-Host "> $exe $($argv -join ' ')" -ForegroundColor DarkGray
    & $exe @argv
    if ($LASTEXITCODE -ne 0) { throw "FAILED (exit $LASTEXITCODE): $exe $($argv -join ' ')" }
}

function Export-Yml {
    Step "8. environment.yml"
    $yml = Join-Path (Split-Path $Repo -Parent) "environment.yml"
    $export = & $CondaExe env export -p $EnvDir --no-builds
    if ($LASTEXITCODE -ne 0) { throw "conda env export failed" }
    $out = @("# Exact package list, exported by setup_env.ps1 on $(Get-Date -Format 'yyyy-MM-dd HH:mm')",
             "# Rebuild with setup_env.ps1 (preferred). torch comes from the cu121 index below.",
             "name: yolov12_botsort")
    foreach ($line in $export) {
        if ($line -match '^(name|prefix):') { continue }
        if ($line -match '^\s+- defaults\s*$') { continue }   # conda-forge only (no Anaconda ToS)
        $out += $line
        if ($line -match '^\s+- pip:\s*$') { $out += "      - --extra-index-url https://download.pytorch.org/whl/cu121" }
    }
    $out | Set-Content -Encoding utf8 $yml
    Write-Host "wrote $yml"
}
if ($ExportOnly) { Export-Yml; return }

# ---- 1. Miniconda, current user only ----
Step "1. Miniconda -> $Conda"
if (-not (Test-Path $CondaExe)) {
    $inst = Join-Path $Root "downloads\Miniconda3-latest-Windows-x86_64.exe"
    if (-not (Test-Path $inst)) {
        Invoke-WebRequest "https://repo.anaconda.com/miniconda/Miniconda3-latest-Windows-x86_64.exe" -OutFile $inst
    }
    # JustMe = no admin. No PATH change, no registry, no shortcuts. /D must be last and unquoted.
    $p = Start-Process -FilePath $inst -Wait -PassThru -ArgumentList `
        "/InstallationType=JustMe","/RegisterPython=0","/AddToPath=0","/NoRegistry=1","/NoShortcuts=1","/S","/D=$Conda"
    if ($p.ExitCode -ne 0 -or -not (Test-Path $CondaExe)) { throw "Miniconda install failed (exit $($p.ExitCode))" }
} else { Write-Host "already installed" }
Run $CondaExe @("--version")

# ---- 2. Conda env with Python 3.11 (conda-forge only: no Anaconda-channel ToS prompt) ----
Step "2. Conda env -> $EnvDir"
if ($Clean -and (Test-Path $EnvDir)) { Run $CondaExe @("env","remove","-p",$EnvDir,"-y") }
if (-not (Test-Path $Py)) {
    Run $CondaExe @("create","-p",$EnvDir,"python=3.11","pip","-c","conda-forge","--override-channels","-y")
} else { Write-Host "env exists" }
Run $Py @("--version")

# Pins that must not drift when later, unpinned requirement files are installed.
$constraints = Join-Path $Root "tmp\constraints.txt"
@("torch==2.2.2","torchvision==0.17.2","torchaudio==2.2.2","numpy==1.26.4") | Set-Content $constraints
$pip = @("-m","pip","install","--disable-pip-version-check","-c",$constraints)

# ---- 3. PyTorch 2.2.2, CUDA 12.1 build (runs on the RTX A4000 / driver CUDA 13.2) ----
Step "3. torch 2.2.2+cu121"
Run $Py ($pip + @("torch==2.2.2","torchvision==0.17.2","torchaudio==2.2.2","--index-url","https://download.pytorch.org/whl/cu121"))

# ---- 4. YOLOv12 Windows requirements (flash-attn is Linux-only and already commented out) ----
Step "4. yolov12\requirements_win.txt"
Run $Py ($pip + @("-r", (Join-Path $Repo "BoT-SORT\yolov12\requirements_win.txt")))

# ---- 5. BoT-SORT requirements + extras from README ----
Step "5. BoT-SORT\requirements.txt + ultralytics, faiss-cpu, seaborn"
Run $Py ($pip + @("-r", (Join-Path $Repo "BoT-SORT\requirements.txt")))
Run $Py ($pip + @("ultralytics","cython","faiss-cpu","seaborn"))
# README installs cocoapi from git; git is not installed and pycocotools==2.0.7 (step 4) is the same package.

# ---- 6. cython_bbox (optional) ----
# cython_bbox ships only as source and needs a C compiler + Windows SDK. On the lab machines the
# Windows SDK is missing (and installing it needs admin), so the build fails with
# "Microsoft Visual C++ 14.0 or greater is required". BoT-SORT\tracker\matching.py falls back to a
# numpy IoU with the identical formula; check_bbox_ious.py proves the two give the same numbers.
Step "6. cython_bbox (optional, numpy fallback if it cannot be built)"
& $Py ($pip + @("cython_bbox"))
if ($LASTEXITCODE -ne 0) {
    Write-Host "cython_bbox could not be built -> using the numpy fallback in tracker\matching.py" -ForegroundColor Yellow
    Run $Py @((Join-Path (Split-Path $Repo -Parent) "check_bbox_ious.py"))
}

# ---- 6b. Seminar tools: figure extraction (extract_figures.py) and slide skeleton (build_skeleton_pptx.py) ----
# Note: pymupdf pulls in pymupdf-layout, whose find_tables() needs a newer onnxruntime than the repo pins;
# extract_figures.py does not use find_tables, and onnxruntime is deliberately left at the repo's version.
Step "6b. pymupdf, python-pptx"
Run $Py ($pip + @("pymupdf","python-pptx"))

# ---- 7. Verify ----
Step "7. Verify"
Run $Py @("-c", "import torch, torchvision, numpy, cv2, ultralytics, lap, faiss; print('torch', torch.__version__, '| cuda', torch.version.cuda, '| gpu', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-'); print('torchvision', torchvision.__version__, '| numpy', numpy.__version__, '| opencv', cv2.__version__, '| ultralytics', ultralytics.__version__)")

# ---- 8. Exact package list -> F:\seminar\code\environment.yml ----
Export-Yml

Step "DONE"
Write-Host "Python: $Py"
