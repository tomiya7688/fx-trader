# 整形の確認、静的検査、テストを順に実行し、最初の失敗の終了コードで終わる。
$root = Split-Path -Parent $PSScriptRoot
$python = "$root/.venv/Scripts/python.exe"
New-Item -ItemType Directory -Force -Path "$root/data" | Out-Null
Set-Location $root
foreach ($step in @(@('-m', 'ruff', 'format', '--check', '.'), @('-m', 'ruff', 'check', '.'), @('scripts/ops/check_research_rules.py'), @('-m', 'pytest', '-q'))) {
    & $python @step
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
exit 0
