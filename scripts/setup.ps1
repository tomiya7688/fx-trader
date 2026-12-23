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
# 宣言した部品は全部入れる(入っていないと、テストが黙って飛ばされる)。torch(約2.5GB)はPyTorchの配布先から取る
& $python -m pip install --disable-pip-version-check --extra-index-url https://download.pytorch.org/whl/cu126 -e "$root[dev,gui,stats,deep,forest,boost,uia]"
exit $LASTEXITCODE
