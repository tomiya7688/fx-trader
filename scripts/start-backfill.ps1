# 過去データの取り込みを別プロセスで開始する。止まった場合は、同じコマンドで続きから再開できる。
# 例: pwsh scripts/start-backfill.ps1 backfill-bitflyer
param(
    [Parameter(Mandatory)]
    [ValidateSet('backfill-bitflyer', 'backfill', 'backfill-fxcm')]
    [string]$Command
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$logs = "$root/data/logs"
New-Item -ItemType Directory -Force -Path $logs | Out-Null
$process = Start-Process -FilePath "$root/.venv/Scripts/python.exe" `
    -ArgumentList '-m', 'fx_trader', $Command -WorkingDirectory $root -WindowStyle Hidden `
    -RedirectStandardOutput "$logs/$Command.out.log" `
    -RedirectStandardError "$logs/$Command.err.log" -PassThru
# PowerShell 5.1では、終わる前にHandleを参照しないと終了コードが空になる
$null = $process.Handle
if ($process.WaitForExit(5000)) {
    Write-Output "終了しました。終了コード $($process.ExitCode) (2は実行中)"
    Get-Content "$logs/$Command.err.log" -Encoding UTF8
    exit $process.ExitCode
}
Write-Output "取り込みを開始しました。ログ: $logs/$Command.out.log"
