# 仮想環境を作り、固定した版の依存を入れる。キャッシュと一時ファイルは作業フォルダの.cacheに置く。
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$tmp = Join-Path $root '.cache'
$env:PIP_CACHE_DIR = "$tmp/pip-cache"
$env:TEMP = "$tmp/build-tmp"
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Force -Path $env:TEMP, "$root/data" | Out-Null
$python = "$root/.venv/Scripts/python.exe"
if (-not (Test-Path $python)) {
    python -m venv "$root/.venv"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
& $python -m pip install --disable-pip-version-check -e "$root[dev]"
exit $LASTEXITCODE
