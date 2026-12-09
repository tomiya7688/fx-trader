# 予測の学習を、銘柄ごとに共通キューへ順に登録する。銘柄の間に他の作業が入れる。
# 例: pwsh -File scripts/train-queued.ps1 -Symbol USD_JPY,EUR_JPY -Horizon 15,60
# 追加の特徴の群(-FeatureGroups)はカンマ区切りか none。指定がなければ予測の設定の群を使う。
param(
    [string[]]$Symbol = @("USD_JPY"),
    [string[]]$Horizon = @("15", "60"),
    [string]$Source = "gmo_fx",
    [string[]]$Method = @("all"),
    # 指定がなければ、共通キューの標準の優先度を使う
    [ValidateRange(1, 9)][int]$Priority,
    [string[]]$FeatureGroups = @()
)
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$root = Split-Path -Parent $PSScriptRoot
# 共通の学習キューの場所: 環境変数 SHARED_QUEUE_HOME を優先し、無ければ同じ階層の既定の場所（道具の場所を決める唯一の入口）
$queue = if (-not [string]::IsNullOrWhiteSpace($env:SHARED_QUEUE_HOME)) { Join-Path $env:SHARED_QUEUE_HOME "Invoke-SharedQueue.ps1" } else { Join-Path $root "../small_projects/shared-queue/Invoke-SharedQueue.ps1" }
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
$groupList = @($FeatureGroups | ForEach-Object { $_ -split "," } | ForEach-Object { $_.Trim() } |
    Where-Object { $_ }) -join ","

$failed = 0
$timedOut = $false
foreach ($symbolName in $Symbol) {
    $command = "& scripts/train-all.ps1 -Symbol $symbolName -Horizon $($Horizon -join ',') " +
        "-Source $Source -Method $Method"
    if ($groupList) { $command += " -FeatureGroups $groupList" }
    $given = @()
    if ($PSBoundParameters.ContainsKey("Priority")) { $given = @("-Priority", $Priority) }
    pwsh -NoProfile -File $queue -Resource gpu-training -Project fx_trader -WorkDir $root `
        @given -Command $command
    # 75は協調中断の完了。失敗にせず、残りは登録せず75のまま返す
    if ($LASTEXITCODE -eq 75) { exit 75 }
    if ($LASTEXITCODE -ne 0) {
        $failed++
        # 待ちの期限切れは再投入せず、残りも登録しない
        if ($LASTEXITCODE -eq 124) {
            $timedOut = $true
            break
        }
    }
}
# 待ちの期限切れは、呼び出し側が見分けられるように124のまま返す
if ($timedOut) { exit 124 }
if ($failed) { exit 1 }
