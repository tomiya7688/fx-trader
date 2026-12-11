# サインインした時に価格の記録、板の記録、先行遅行の記録、仮想取引、記録の見張りを始めるタスクを登録する。-Remove で5つの登録を解除する。
# 管理者の権限とパスワードの保存は使わない。サインインする前は動かない。
# -WatchOnly は記録の見張りだけを登録し、すぐに始める。見張りは5分ごとに起こし直す(動いていれば何もしない)。
# -Only 名前,... は指定した名前のタスクだけを対象にする(解除も登録も)。登録した後は、そのタスクをすぐに始める。
param([switch]$Remove, [switch]$WatchOnly, [string[]]$Only)
$ErrorActionPreference = 'Stop'
$tasks = @(
    @{ Name = 'fx_trader-recorder'; Command = 'record'; Description = 'fx_trader の価格の記録' }
    @{ Name = 'fx_trader-book'; Command = 'record-book'; Description = 'fx_trader の板と約定の記録' }
    @{ Name = 'fx_trader-leadlag'; Command = 'record-leadlag'; Description = 'fx_trader の先行遅行の記録' }
    @{ Name = 'fx_trader-paper'; Command = 'paper'; Description = 'fx_trader の仮想取引' }
    @{ Name = 'fx_trader-watch'; Command = 'services watch price book leadlag --loop 60'; Description = 'fx_trader の記録の見張り(止まった・固まった記録を直す)' }
)
if ($Only) { $tasks = $tasks | Where-Object { $_.Name -in $Only } }
if ($Remove) {
    foreach ($task in $tasks) {
        $name = $task.Name
        if (Get-ScheduledTask -TaskName $name -ErrorAction SilentlyContinue) {
            Unregister-ScheduledTask -TaskName $name -Confirm:$false
            Write-Output "登録を解除しました: $name"
        } else {
            Write-Output "登録されていません: $name"
        }
    }
    exit 0
}
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.venv\Scripts\pythonw.exe'
if (-not (Test-Path $python)) {
    Write-Output '先に scripts/setup.ps1 を実行してください。'
    exit 1
}
$user = "$env:USERDOMAIN\$env:USERNAME"
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $user
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited
# 実行時間の上限(既定は3日)をなくし、電池でも止めない。二重には起動しない
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable `
    -MultipleInstances IgnoreNew -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)
if ($WatchOnly) { $tasks = $tasks | Where-Object { $_.Name -eq 'fx_trader-watch' } }
# 見張りが終了しても戻るように、5分ごとの起動を足す
$repeat = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) `
    -RepetitionInterval (New-TimeSpan -Minutes 5)
foreach ($task in $tasks) {
    $name = $task.Name
    $triggers = if ($name -eq 'fx_trader-watch') { @($trigger, $repeat) } else { $trigger }
    $action = New-ScheduledTaskAction -Execute $python -Argument "-m fx_trader $($task.Command)" `
        -WorkingDirectory $root
    Register-ScheduledTask -TaskName $name -Action $action -Trigger $triggers -Principal $principal `
        -Settings $settings -Description $task.Description -Force | Out-Null
    if ($name -eq 'fx_trader-watch' -or $Only) { Start-ScheduledTask -TaskName $name }
    Write-Output "登録しました: $name"
}
