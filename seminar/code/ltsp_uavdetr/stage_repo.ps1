# STEP 4: build the public commit from an ALLOW-LIST (student's decision 2026-12-27): README, scripts, named result summaries.
# Internal notes, status files and logs are never copied. This script commits; it NEVER pushes.
#   -Amend        replace the last (unpushed) commit
#   -WithLtsp     also add ltsp_uavdetr\PREDICTION.md + RESULTS.md (after the test run)
# The Windows user name (student number) is masked in the copies; the originals on F: are not changed.
param([string]$Message = "Add seminar scripts, run instructions and result summaries", [switch]$Amend, [switch]$WithLtsp)
$ErrorActionPreference = "Stop"
$git = "D:\seminar_env\tools\mingit\cmd\git.exe"; $repo = "D:\seminar_env\repo\UAVDETR"
$items = @(@{ from = "F:\seminar\README_SEMINAR.md"; to = "README_SEMINAR.md" })
foreach ($f in Get-ChildItem F:\seminar\code -File | Where-Object { $_.Extension -in ".py", ".ps1", ".cmd" -and $_.Name -notmatch "^(build_|make_|fix_|add_|extract_)" }) { $items += @{ from = $f.FullName; to = "seminar/code/$($f.Name)" } }
foreach ($d in "ltsp", "ltsp_uavdetr") { foreach ($f in Get-ChildItem "F:\seminar\code\$d" -File | Where-Object Extension -in ".py", ".ps1", ".cmd") { $items += @{ from = $f.FullName; to = "seminar/code/$d/$($f.Name)" } } }
$results = @("repro_final.md", "dut_test_eval.md", "reid_heldout/RESULTS.md", "gt_as_dets/RESULTS.md", "gt_as_dets/trackeval.json", "gt_as_dets/sequences.txt", "dut_test_dedup/eval_dedup.json")
if ($WithLtsp) { $results += "ltsp_uavdetr/PREDICTION.md", "ltsp_uavdetr/RESULTS.md" }
foreach ($r in $results) { $items += @{ from = "F:\seminar\results\$r"; to = "seminar/results/$r" } }
foreach ($i in $items) { if (-not (Test-Path $i.from)) { throw "missing: $($i.from)" } }
foreach ($i in $items) {
  $dst = Join-Path $repo $i.to; New-Item -ItemType Directory -Force (Split-Path $dst) | Out-Null
  $t = [IO.File]::ReadAllText($i.from) -replace [regex]::Escape($env:USERNAME), "<user>"
  [IO.File]::WriteAllText($dst, $t)
}
function Invoke-Git { & $git -C $repo -c core.safecrlf=false -c core.autocrlf=false @args; if ($LASTEXITCODE) { throw "git $($args[0]) failed" } }
Invoke-Git config user.name "RoiCohen141"; Invoke-Git config user.email "RoiCohen141@users.noreply.github.com"
Invoke-Git rm -r -q --cached --ignore-unmatch seminar README_SEMINAR.md   # index only: nothing is deleted from disk
foreach ($i in $items) { Invoke-Git add -- $i.to }

# scan exactly what is staged, before committing
$staged = @(& $git -C $repo diff --cached --name-only origin/master)
$extra = @($staged | Where-Object { $_ -notin $items.to }); if ($extra) { throw "not on the allow-list: $extra" }
$bad = @($staged | Where-Object { $_ -match "HEALTH_CHECK|STATUS|PROGRESS|queue_status|SUBMISSION_NOTES|problems|SNAPSHOT|\.(pt|pth|log|zip)$" }); if ($bad) { throw "internal file: $bad" }
$pattern = "$env:USERNAME|@ma" + "il\.|@gm" + "ail|hf" + "_[A-Za-z0-9]{20}|gh" + "[pousr]_[A-Za-z0-9]{20}|sk-a" + "nt|AK" + "IA[0-9A-Z]{16}|BEGIN [A-Z ]*PRIV" + "ATE KEY"
$leak = & $git -C $repo grep --cached -n -I -i -E $pattern -- $staged
if ($leak) { $leak; throw "private text found, not committing" }
if ($Amend) { Invoke-Git commit -q --amend -m $Message } else { Invoke-Git commit -q -m $Message }
& $git -C $repo log -2 --format="%h %an <%ae> | %s"
"files in the public repo that are not in upstream ($(@($staged).Count)), privacy scan clean:"; $staged
"NOT pushed."
