# 作業コピーのテスト環境(.venv)を作る。何度実行しても同じ結果になる。
# 部品は本体の .venv を参照し、ソースは作業コピーの src を指す(本体の editable 指定は本体の src を指すため)。
# ruff.exe は作業コピーへ写す。無いと python -m ruff が PATH の別の版を使い、静的検査が失敗する。
$root = (Split-Path -Parent $PSScriptRoot).Replace('\', '/')
$common = git -C $root rev-parse --path-format=absolute --git-common-dir
if ($LASTEXITCODE -ne 0) { Write-Output 'setup-worktree: gitの共通フォルダが分かりません'; exit 1 }
$main = (Split-Path -Parent $common).Replace('\', '/')
if ($main -eq $root) { Write-Output 'setup-worktree: 本体のリポジトリでは使いません(scripts/setup.ps1 を使います)'; exit 1 }
$mainPython = "$main/.venv/Scripts/python.exe"
if (-not (Test-Path $mainPython)) { Write-Output "setup-worktree: 本体の環境がありません: $mainPython"; exit 1 }
if (-not (Test-Path "$root/.venv/Scripts/python.exe")) {
    & $mainPython -m venv --without-pip "$root/.venv"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
# pywin32(win32api など)は本体の pywin32.pth と同じ経路を足す。足さないと UI Automation(pywinauto)が読めない
# bootstrap の import は、本体に pywin32 がある時(pywin32.pth と win32/lib/pywin32_bootstrap.py の両方)だけ書く。無いのに書くと起動時に失敗する
$site = "$main/.venv/Lib/site-packages"
$pth = @("$root/src", $site, "$site/win32", "$site/win32/lib", "$site/pythonwin")
if ((Test-Path "$site/pywin32.pth") -and (Test-Path "$site/win32/lib/pywin32_bootstrap.py")) {
    $pth += "import pywin32_bootstrap"
}
Set-Content -Path "$root/.venv/Lib/site-packages/work.pth" -Value $pth -Encoding utf8NoBOM
Copy-Item "$main/.venv/Scripts/ruff.exe" "$root/.venv/Scripts/ruff.exe" -Force
# 指定の版と実際の版が違うまま検査へ進まないようにする
$pin = [regex]::Match((Get-Content "$root/pyproject.toml" -Raw), 'ruff==([0-9.]+)').Groups[1].Value
$actual = & "$root/.venv/Scripts/python.exe" -m ruff --version
if ($actual -ne "ruff $pin") { Write-Output "setup-worktree: ruff の版が違います(指定 $pin、実際 $actual)。本体で scripts/setup.ps1 を実行してください"; exit 1 }
Write-Output "setup-worktree: 完了($actual)"
exit 0
