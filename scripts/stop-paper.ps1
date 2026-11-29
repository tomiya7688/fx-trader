# 仮想取引の処理を止める。処理番号のファイルと実行内容が一致する場合だけ停止する。
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$pidFile = "$root/data/paper.pid"
if (-not (Test-Path $pidFile)) {
    Write-Output '仮想取引の処理番号がありません。'
    exit 0
}
$id = 0
if (-not [int]::TryParse("$(Get-Content $pidFile -Raw)".Trim(), [ref]$id)) {
    Write-Output '仮想取引の処理番号を読めません。'
    exit 1
}
$found = Get-CimInstance Win32_Process -Filter "ProcessId=$id"
if ($found -and $found.Name -match '^pythonw?\.exe$' -and
    $found.CommandLine -match '-m\s+fx_trader\s+paper\s*$') {
    Stop-Process -Id $id
    Write-Output "仮想取引を停止しました (処理番号 $id)。"
} else {
    Write-Output '仮想取引は動いていません。'
}
Remove-Item $pidFile
exit 0
