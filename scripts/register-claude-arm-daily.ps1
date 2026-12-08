# Haiku の予想(scripts/ops/claude_arm_daily.py)を、毎日1回動かすタスク fx_trader-claude-arm を登録する。
# 既定の 07:30(日本時間)は、米国株の終値(日本時間の朝6時ごろ)のあと、次の取引日の 00:00 UTC(日本時間9時)より前。
# 例: pwsh -File scripts/register-claude-arm-daily.ps1            (登録。時刻は -At で変える)
#     pwsh -File scripts/register-claude-arm-daily.ps1 -DryRun    (登録せず、内容だけを表示)
#     pwsh -File scripts/register-claude-arm-daily.ps1 -Remove    (登録を解除)
# 管理者の権限とパスワードの保存は使わない。サインインしている間だけ動き、失敗しても繰り返さない。
# AI(claude CLI の haiku)を呼ぶため、毎日の前向きの確認(fx_trader-daily-forward)とは別のタスクにする。
param(
    [string]$At = '07:30',
    [switch]$DryRun,
    [switch]$Remove
)
$ErrorActionPreference = 'Stop'
$name = 'fx_trader-claude-arm'
if ($Remove) {
    if (Get-ScheduledTask -TaskName $name -ErrorAction SilentlyContinue) {
        Unregister-ScheduledTask -TaskName $name -Confirm:$false
        Write-Output "登録を解除しました: $name"
    } else {
        Write-Output "登録されていません: $name"
    }
    exit 0
}
$root = Split-Path -Parent $PSScriptRoot
# 画面を出さないpythonwで動かす
$python = Join-Path $root '.venv/Scripts/pythonw.exe'
if (-not (Test-Path $python)) {
    Write-Output '.venv がありません。scripts/setup.ps1 を先に実行してください。登録しません。'
    exit 1
}
$argument = 'scripts/ops/claude_arm_daily.py'
if ($DryRun) {
    Write-Output "登録する内容(まだ登録していません): $name"
    Write-Output "  毎日 $At、作業の場所はリポジトリの直下、実行は pythonw $argument"
    exit 0
}
$user = "$env:USERDOMAIN\$env:USERNAME"
$trigger = New-ScheduledTaskTrigger -Daily -At $At
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited
# 逃した回は次のサインインで1回だけ動かす。二重には起動しない。長引けば30分で打ち切る
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Minutes 30) `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable `
    -MultipleInstances IgnoreNew -Priority 5
$action = New-ScheduledTaskAction -Execute $python -Argument $argument -WorkingDirectory $root
Register-ScheduledTask -TaskName $name -Action $action -Trigger $trigger -Principal $principal `
    -Settings $settings -Description 'fx_trader の Haiku の予想(米国株の次の取引日)' -Force | Out-Null
Write-Output "登録しました: $name (毎日 $At)"
