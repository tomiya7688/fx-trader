# 予測の学習を銘柄と時間幅ごとに1回ずつ順に実行し、所要時間と最大メモリを表示する。
# 1回の学習で、指定した手法(カンマ区切りか all)と全部の建てる判定の方式を評価する。
# 時間幅(-Horizon)は分で指定する。1440は当日の終わり(次の日本時間3時30分の全決済)まで、
# 11440は1日後(24時間後に決済する)を表す。
# 追加の特徴の群(-FeatureGroups)はカンマ区切りか none。指定がなければ予測の設定の群を使う。
# 共通の学習キュー経由で起動する: Invoke-TrainingQueue.ps1 -Command '& scripts/train-all.ps1 ...'
param(
    [string[]]$Symbol = @("USD_JPY"),
    [string[]]$Horizon = @("15"),
    [string[]]$Source = @("gmo_fx"),
    [string[]]$Method = @("all"),
    [string[]]$FeatureGroups = @()
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root ".venv/Scripts/python.exe"
$logDirectory = Join-Path $root "data/logs"
New-Item -ItemType Directory -Force $logDirectory | Out-Null

# pwsh -File では配列が1つの文字列になるため、カンマで分ける
$Symbol = @($Symbol | ForEach-Object { $_ -split "," })
$Source = @($Source | ForEach-Object { $_ -split "," })
# 整数の型で受け取ると「240,1440」が桁区切りのある1つの数になるため、文字で受け取って分ける
$Horizon = [int[]]@($Horizon | ForEach-Object { $_ -split "," })
# 手法はカンマ区切りのまま、学習のコマンドに1回で渡す。
# 引数の$Methodは配列型で、代入すると配列に戻り引数一覧が入れ子になるため、別の変数にする
$methodList = @($Method | ForEach-Object { $_ -split "," } | ForEach-Object { $_.Trim() }) -join ","
# 特徴の群もカンマ区切りの1つの引数にする。指定がなければ空
$groupList = @($FeatureGroups | ForEach-Object { $_ -split "," } | ForEach-Object { $_.Trim() } |
    Where-Object { $_ }) -join ","

$failed = 0
foreach ($sourceName in $Source) {
    foreach ($symbolName in $Symbol) {
        foreach ($minutes in $Horizon) {
            $methodLabel = $methodList -replace ",", "+"
            $name = "train-$sourceName-$symbolName-$minutes-$methodLabel"
            # 群の指定が違う実行の記録を、上書きしない
            if ($groupList) { $name += "-" + ($groupList -replace ",", "+") }
            $out = Join-Path $logDirectory "$name.out.log"
            $err = Join-Path $logDirectory "$name.err.log"
            $arguments = @(
                "-m", "fx_trader", "train", "--symbol", $symbolName, "--horizon", "$minutes",
                "--source", $sourceName, "--method", $methodList
            )
            if ($groupList) { $arguments += @("--feature-groups", $groupList) }
            $watch = [Diagnostics.Stopwatch]::StartNew()
            $process = Start-Process -FilePath $python -ArgumentList $arguments -WorkingDirectory $root `
                -RedirectStandardOutput $out -RedirectStandardError $err -NoNewWindow -PassThru
            $null = $process.Handle
            $peak = 0
            while (-not $process.WaitForExit(3000)) {
                # 仮想環境の起動役の子が本体なので、子の最大値を調べる
                $children = Get-CimInstance Win32_Process -Filter "ParentProcessId=$($process.Id)"
                foreach ($child in $children) {
                    $peak = [Math]::Max($peak, [long]$child.PeakWorkingSetSize)
                }
            }
            $watch.Stop()
            $code = $process.ExitCode
            # 75は協調中断の完了（要求に応じてチェックポイントを保存して止まった）。失敗にせず、
            # 残りの時間幅は走らせず75のまま返し、共通キューが再開できるようにする
            if ($code -eq 75) { exit 75 }
            if ($code -ne 0) { $failed++ }
            "{0}: exit={1} 秒={2:N0} 最大メモリ={3:N0}MB" -f $name, $code, $watch.Elapsed.TotalSeconds, ($peak / 1KB)
        }
    }
}
if ($failed) { exit 1 }
