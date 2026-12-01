# 先行遅行の記録(公開配信の受信だけ。注文は送らない)を、画面を出さない別プロセスで開始する。
# -Data は保存先のフォルダ。二重の起動は、同じコマンドのプロセスがあれば断る(終了コード2)。
param([string]$Data = '')
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$python = "$root/.venv/Scripts/python.exe"
if (-not $Data) { $Data = "$root/data" }
$running = Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -match 'fx_trader record-leadlag' }
if ($running) {
    Write-Output '先行遅行の記録は実行中です。'
    exit 2
}
$logs = "$Data/logs"
New-Item -ItemType Directory -Force -Path $logs | Out-Null
# 呼び出し元の画面やセッションが閉じても止まらないように、WMIで親のないプロセスとして起動する
$line = '"{0}" -X utf8 -u -m fx_trader record-leadlag --db "{1}/leadlag.sqlite3"' -f $python, $Data
$line = 'cmd.exe /s /c "{0} 1>"{1}/leadlag.log" 2>"{1}/leadlag.err.log""' -f $line, $logs
$made = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
    CommandLine = $line; CurrentDirectory = (Resolve-Path $root).Path
}
if ($made.ReturnValue -ne 0) {
    Write-Output "先行遅行の記録を開始できません。戻り値 $($made.ReturnValue)"
    exit 1
}
Start-Sleep -Seconds 4
if (-not (Get-Process -Id $made.ProcessId -ErrorAction SilentlyContinue)) {
    Write-Output "先行遅行の記録がすぐに終わりました。ログ: $logs/leadlag.err.log"
    exit 1
}
Write-Output "先行遅行の記録を開始しました。ログ: $logs/leadlag.err.log"
