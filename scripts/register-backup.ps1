# 記録の保存先の控え(scripts/ops/backup_stores.py)を、1日1回取るタスク fx_trader-backup を登録する。
# 例: pwsh -File scripts/register-backup.ps1            (登録。時刻は -At で変える)
#     pwsh -File scripts/register-backup.ps1 -DryRun    (登録せず、内容だけを表示)
#     pwsh -File scripts/register-backup.ps1 -Remove    (登録を解除)
# 管理者の権限とパスワードの保存は使わない。サインインしている間だけ動き、失敗しても繰り返さない。
# 写し先は data/backup_dest.txt か環境変数 FX_TRADER_BACKUP_DIR で先に指定する。
# 結果は写し先の last_backup.json に残り、毎日の確認が失敗と古さを知らせる。
param(
    [string]$At = '03:00',
    [switch]$DryRun,
    [switch]$Remove
)
$ErrorActionPreference = 'Stop'
$name = 'fx_trader-backup'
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
$argument = 'scripts/ops/backup_stores.py'
if ($DryRun) {
    Write-Output "登録する内容(まだ登録していません): $name"
    Write-Output "  毎日 $At、作業の場所はリポジトリの直下、実行は pythonw $argument"
    exit 0
}
$user = "$env:USERDOMAIN\$env:USERNAME"
$trigger = New-ScheduledTaskTrigger -Daily -At $At
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited
# 既定の優先度は通常以下で、CPUが混むと止まったままになるので、通常(5)にする
# 逃した回は次のサインインで1回だけ動かす。二重には起動しない。長引けば1時間で打ち切る
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Hours 1) `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable `
    -MultipleInstances IgnoreNew -Priority 5
$action = New-ScheduledTaskAction -Execute $python -Argument $argument -WorkingDirectory $root
Register-ScheduledTask -TaskName $name -Action $action -Trigger $trigger -Principal $principal `
    -Settings $settings -Description 'fx_trader の記録の保存先の控え' -Force | Out-Null
Write-Output "登録しました: $name (毎日 $At)"
