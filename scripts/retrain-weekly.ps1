# 週1回の学習し直し。指定の銘柄と時間幅を学習し、全部が成功した場合だけ組み合わせの選び直しを登録する。
# 例: pwsh -File scripts/retrain-weekly.ps1 -Source gmo_fx -Symbol USD_JPY,EUR_JPY -Horizon 60,240
# 学習は scripts/train-queued.ps1 で共通キュー(gpu-training)に順に登録し、終わるまで待つ。
# 学習の失敗と待ちの期限切れ(124)は、その終了コードで終わる。再投入せず、今の版を使い続ける。
# 新しい組み合わせは、仮想取引の候補の口座で比べてから入れ替わる(docs/features/virtual-trading.md)。
param(
    [Parameter(Mandatory = $true)][string]$Source,
    [Parameter(Mandatory = $true)][string[]]$Symbol,
    [Parameter(Mandatory = $true)][string[]]$Horizon,
    [string[]]$Method = @("all"),
    # 指定がなければ、共通キューの標準の優先度を使う
    [ValidateRange(1, 9)][int]$Priority
)
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$root = Split-Path -Parent $PSScriptRoot
$train = Join-Path $PSScriptRoot "train-queued.ps1"
# 共通キューの場所: 環境変数 SHARED_QUEUE_HOME を優先し、無ければ同じ階層の既定の場所（道具の場所を決める唯一の入口）
$queue = if (-not [string]::IsNullOrWhiteSpace($env:SHARED_QUEUE_HOME)) { Join-Path $env:SHARED_QUEUE_HOME "Invoke-SharedQueue.ps1" } else { Join-Path $root "../small_projects/shared-queue/Invoke-SharedQueue.ps1" }
foreach ($path in @($train, $queue)) {
    if (-not (Test-Path $path)) {
        Write-Output "必要なスクリプトがありません: $path"
        exit 1
    }
}

# pwsh -File では配列が1つの文字列になるため、カンマで分けてから1つの指定にまとめる
$symbolList = @($Symbol | ForEach-Object { $_ -split "," } | ForEach-Object { $_.Trim() } |
    Where-Object { $_ }) -join ","
$horizonList = @($Horizon | ForEach-Object { $_ -split "," } | ForEach-Object { $_.Trim() } |
    Where-Object { $_ }) -join ","
$methodList = @($Method | ForEach-Object { $_ -split "," } | ForEach-Object { $_.Trim() } |
    Where-Object { $_ }) -join ","
$given = @()
if ($PSBoundParameters.ContainsKey("Priority")) { $given = @("-Priority", $Priority) }

# 学習。子のpwshで動かし、終了コードだけを受け取る
pwsh -NoProfile -File $train -Source $Source -Symbol $symbolList -Horizon $horizonList `
    -Method $methodList @given
$code = $LASTEXITCODE
if ($code -ne 0) {
    if ($code -eq 124) {
        Write-Output "学習の待ちが期限切れです。再投入せず、今の版を使い続けます(終了コード124)"
    } else {
        Write-Output "学習に失敗しました。組み合わせを選び直さず、今の版を使い続けます(終了コード$code)"
    }
    exit $code
}

# 組み合わせの選び直しを、共通キューに1回だけ登録して終わるまで待つ
$python = Join-Path $root ".venv/Scripts/python.exe"
$command = "& '$python' -m fx_trader portfolio --source $Source"
pwsh -NoProfile -File $queue -Resource gpu-training -Project fx_trader -WorkDir $root `
    @given -Command $command
$code = $LASTEXITCODE
if ($code -ne 0) {
    Write-Output "組み合わせの選び直しが終わりません。再投入しません(終了コード$code)"
}
exit $code
