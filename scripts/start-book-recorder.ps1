# 板と約定の記録を、画面を出さない別プロセスで開始する。-Foreground はこの画面で実行する。
# 二重に起動した場合、後から起動した方は終了コード2で終わる。
param([switch]$Foreground)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$python = "$root/.venv/Scripts/python.exe"
if ($Foreground) {
    Set-Location $root
    & $python -m fx_trader record-book
    exit $LASTEXITCODE
}
$logs = "$root/data/logs"
New-Item -ItemType Directory -Force -Path $logs | Out-Null
# 起動直後の失敗はログの設定前に起きるため、標準エラーも残す
$process = Start-Process -FilePath $python -ArgumentList '-m', 'fx_trader', 'record-book' `
    -WorkingDirectory $root -WindowStyle Hidden -PassThru `
    -RedirectStandardError "$logs/book.err.log"
# PowerShell 5.1では、終わる前にHandleを参照しないと終了コードが空になる
$null = $process.Handle
if ($process.WaitForExit(5000)) {
    Write-Output "板の記録を開始できません。終了コード $($process.ExitCode) (2は実行中)"
    exit $process.ExitCode
}
Write-Output "板の記録を開始しました。ログ: $root/data/logs/book.log"
