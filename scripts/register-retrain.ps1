# 週1回の学習し直し(scripts/retrain-weekly.ps1)を、毎週土曜12時に動かすタスク fx_trader-retrain を登録する。
# 例: pwsh -File scripts/register-retrain.ps1 -Source gmo_fx -Symbol USD_JPY,EUR_JPY -Horizon 60,240
# -Remove で登録を解除する。GPUを長く使うので、対象は利用者が決めて指定する。
# 管理者の権限とパスワードの保存は使わない。サインインしている間だけ動き、失敗しても繰り返さない。
param(
    [string]$Source,
    [string[]]$Symbol = @(),
    [string[]]$Horizon = @(),
    [string[]]$Method = @("all"),
    [switch]$Remove
)
$ErrorActionPreference = 'Stop'
$name = 'fx_trader-retrain'
if ($Remove) {
    if (Get-ScheduledTask -TaskName $name -ErrorAction SilentlyContinue) {
        Unregister-ScheduledTask -TaskName $name -Confirm:$false
        Write-Output "登録を解除しました: $name"
    } else {
        Write-Output "登録されていません: $name"
    }
    exit 0
}

# pwsh -File では配列が1つの文字列になるため、カンマで分けてから1つの指定にまとめる
$symbolList = @($Symbol | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() } |
    Where-Object { $_ }) -join ','
$horizonList = @($Horizon | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() } |
    Where-Object { $_ }) -join ','
$methodList = @($Method | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() } |
    Where-Object { $_ }) -join ','
if (-not $Source -or -not $symbolList -or -not $horizonList) {
    Write-Output '対象の -Source、-Symbol、-Horizon を指定してください。登録しません。'
    exit 1
}
$pwsh = Get-Command pwsh -ErrorAction SilentlyContinue
if (-not $pwsh) {
    Write-Output 'pwsh(PowerShell 7)がありません。登録しません。'
    exit 1
}
$root = Split-Path -Parent $PSScriptRoot
$script = Join-Path $PSScriptRoot 'retrain-weekly.ps1'
$argument = "-NoProfile -File `"$script`" -Source $Source -Symbol $symbolList " +
    "-Horizon $horizonList -Method $methodList"
# 優先度はタスクに固定せず、共通キューの標準(プロジェクトの登録の値)を使う

$user = "$env:USERDOMAIN\$env:USERNAME"
$trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Saturday -At '12:00'
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited
# 学習は長いので実行時間の上限をなくす。電池でも止めない。二重には起動しない。
# 失敗した時に繰り返す設定(RestartCount)は付けない。再投入しない決まりのため
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable `
    -MultipleInstances IgnoreNew
$action = New-ScheduledTaskAction -Execute $pwsh.Source -Argument $argument -WorkingDirectory $root
Register-ScheduledTask -TaskName $name -Action $action -Trigger $trigger -Principal $principal `
    -Settings $settings -Description 'fx_trader の週1回の学習し直し' -Force | Out-Null
Write-Output "登録しました: $name (毎週土曜12時。$argument)"
