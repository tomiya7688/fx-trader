# 予測の学習を、銘柄ごとに共通キューへ順に登録する。銘柄の間に他の作業が入れる。
# 例: pwsh -File scripts/train-queued.ps1 -Symbol USD_JPY,EUR_JPY -Horizon 15,60
param(
    [string[]]$Symbol = @("USD_JPY"),
    [string[]]$Horizon = @("15", "60"),
    [string]$Source = "gmo_fx",
    [string[]]$Method = @("all"),
    [ValidateRange(1, 9)][int]$Priority = 5
)
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$root = Split-Path -Parent $PSScriptRoot
# 共通の学習キューは、この作業フォルダと同じ階層に置いてある別の道具です
$queue = Join-Path $root "../small_projects/shared-queue/Invoke-SharedQueue.ps1"
if (-not (Test-Path $queue)) {
    Write-Output "共通の学習キューがありません: $queue"
    exit 1
}

# pwsh -File では配列が1つの文字列になるため、カンマで分ける
$Symbol = @($Symbol | ForEach-Object { $_ -split "," })
# 整数の型で受け取ると「15,60」が桁区切りのある1つの数になるため、文字で受け取って分ける
$Horizon = [int[]]@($Horizon | ForEach-Object { $_ -split "," })
# 手法はカンマ区切りか all のまま渡す。1回の学習で全部の手法と方式を評価する
$Method = @($Method | ForEach-Object { $_ -split "," } | ForEach-Object { $_.Trim() }) -join ","

$failed = 0
foreach ($symbolName in $Symbol) {
    $command = "& scripts/train-all.ps1 -Symbol $symbolName -Horizon $($Horizon -join ',') " +
        "-Source $Source -Method $Method"
    pwsh -NoProfile -File $queue -Resource gpu-training -Project fx_trader -WorkDir $root `
        -Priority $Priority -Command $command
    if ($LASTEXITCODE -ne 0) {
        $failed++
        # 待ちの期限切れは再投入せず、残りも登録しない
        if ($LASTEXITCODE -eq 124) { break }
    }
}
if ($failed) { exit 1 }
