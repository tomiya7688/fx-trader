# 過去データの取り込みを止める。同じコマンドで続きから再開できる。
# 例: pwsh scripts/stop-backfill.ps1 backfill
param(
    [Parameter(Mandatory)]
    [ValidateSet('backfill-bitflyer', 'backfill', 'backfill-fxcm')]
    [string]$Command
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
# 仮想環境の起動用と本体の2つの処理を、コマンドの末尾まで一致する場合だけ止める
$pattern = [regex]::Escape((Join-Path $root '.venv')).Replace('\\', '[\\/]') +
    '.*-m\s+fx_trader\s+' + [regex]::Escape($Command) + '\s*$'
$found = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
        Where-Object { $_.CommandLine -match $pattern })
if ($found.Count -eq 0) {
    Write-Output "実行中ではありません: $Command"
    exit 0
}
foreach ($process in $found) {
    # 親の停止で子が先に終わることがあるため、個々の失敗は後でまとめて調べる
    Stop-Process -Id $process.ProcessId -ErrorAction SilentlyContinue
}
$ids = @($found | ForEach-Object { $_.ProcessId })
Wait-Process -Id $ids -Timeout 10 -ErrorAction SilentlyContinue
if (Get-Process -Id $ids -ErrorAction SilentlyContinue) {
    Write-Output "停止できませんでした: $Command"
    exit 1
}
Write-Output "停止しました: $Command"
exit 0
