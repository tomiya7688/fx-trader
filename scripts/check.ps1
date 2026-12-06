# 整形の確認、静的検査、テストを順に実行し、最初の失敗の終了コードで終わる。
$root = Split-Path -Parent $PSScriptRoot
$python = "$root/.venv/Scripts/python.exe"
New-Item -ItemType Directory -Force -Path "$root/data" | Out-Null
Set-Location $root
# 共通キューの外でGPUを使わない(他の学習と取り合うと、テストが止まる)
$env:CUDA_VISIBLE_DEVICES = '-1'
# テストの終了の直前から監視し、ネイティブコードで落ちた場所を残す(tests/conftest.py)
$probe = "$root/data/exit_crash.txt"
Remove-Item $probe -Force -ErrorAction SilentlyContinue
$env:FX_TRADER_CRASH_PROBE = $probe
foreach ($step in @(@('scripts/ops/check_research_rules.py'), @('-m', 'ruff', 'format', '--check', '.'), @('-m', 'ruff', 'check', '.'), @('-m', 'pytest', '-q', '-rfE'))) {
    & $python @step
    # どの段が失敗したかを残す。テストの要約が全部合格でも、終了コードが0でない回があるため
    if ($LASTEXITCODE -ne 0) {
        $code = $LASTEXITCODE
        Write-Output "check: 失敗した段「$($step -join ' ')」終了コード $code"
        if (Test-Path $probe) { Get-Content $probe -Encoding utf8 }
        exit $code
    }
}
exit 0
