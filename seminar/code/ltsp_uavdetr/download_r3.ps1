<#
download_ltsp.ps1 -- (re)download the LTS-P competition data from Zenodo onto D:, verify md5, extract (idempotent).

  powershell -ExecutionPolicy Bypass -File F:\seminar\code\ltsp\download_ltsp.ps1            # Test + BB2P fix, then Train
  powershell -ExecutionPolicy Bypass -File F:\seminar\code\ltsp\download_ltsp.ps1 -OnlyTest  # Test + BB2P fix only

Order: Test.zip (needed for the submission) -> BB2P_02_corrected.zip -> extract test + apply fix -> Train.zip -> extract train.
Strictly one download at a time and one writer per file (problems.md 2026-11-28: two curls on one file corrupt it):
a retry resumes the SAME file with the same single curl only after the previous curl has exited.
A file whose md5 is already correct is not downloaded again. md5 values from the Zenodo API (2026-11-29).
#>
param([switch]$OnlyTest, [Parameter(Mandatory)][string]$Name, [string]$Extract)
$ErrorActionPreference = "Stop"
$Raw = "D:\seminar_env\datasets\LTS-P\raw"
$Py  = "D:\seminar_env\envs\uavdetr\python.exe"
New-Item -ItemType Directory -Force $Raw | Out-Null
$files = [ordered]@{
  "Test.zip"              = @("https://zenodo.org/api/records/16299533/files/Test.zip/content",              "150cd74c6c30d97c26ef1f0582dd0822", 3774316921)
  "BB2P_02_corrected.zip" = @("https://zenodo.org/api/records/16601508/files/BB2P_02_corrected.zip/content", "97826ea020dbd7ff4428ac900484d2b9", 87649397)
  "Train.zip"             = @("https://zenodo.org/api/records/15853476/files/Train.zip/content",             "d888235326ea6c939bbdb65258b8b407", 3765271994)
}
function Log($m) { Write-Host "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $m" }

function Get-One($name) {
  $url, $md5, $size = $files[$name]; $out = Join-Path $Raw $name
  if ((Test-Path $out) -and (Get-Item $out).Length -eq $size) {
    if ((Get-FileHash $out -Algorithm MD5).Hash.ToLower() -eq $md5) { Log "$name already OK (md5)"; return }
    Log "$name has the right size but a wrong md5 -> renamed .bad"; Move-Item $out "$out.$(Get-Date -Format HHmmss).bad"
  }
  for ($try = 1; $try -le 6; $try++) {
    Log "$name download attempt $try"
    & curl.exe -L --fail --silent --show-error --retry 3 -C - -o $out $url   # waits for curl to exit: single writer
    if ((Test-Path $out) -and (Get-Item $out).Length -eq $size) { break }
    if ((Test-Path $out) -and (Get-Item $out).Length -gt $size) { Log "$name larger than expected -> renamed .bad"; Move-Item $out "$out.$(Get-Date -Format HHmmss).bad" }
    Start-Sleep 20
  }
  $h = (Get-FileHash $out -Algorithm MD5).Hash.ToLower()
  if ($h -ne $md5) { throw "$name md5 mismatch: $h != $md5" }
  Log "$name OK: $((Get-Item $out).Length) B, md5 $h"
}

# r3 (2026-12-27): one process per file, so the 3 zips download in parallel, still one writer per file
Get-One $Name
if ($Extract) {
  while (-not (Test-Path "D:\seminar_env\envs\uavdetr\.dec11_ok")) { Start-Sleep 5 }
  if ($Extract -eq "test") { while (-not (Select-String -Path D:\seminar_env\logs\dl_BB2P.log -Pattern 'BB2P_02_corrected.zip (OK|already OK)' -Quiet -ErrorAction Ignore)) { Start-Sleep 5 } }
  Log "extract $Extract"; & $Py -I -X utf8 F:\seminar\code\ltsp\ltsp_extract.py $Extract; if ($LASTEXITCODE) { throw "extract failed" }
}
Log "ALL DONE $Name"
