# 収集データ(data)を指定のフォルダへ移し、data を接続(ジャンクション)にする。
# 元のデータは消さずに data.moved-日付 へ名前を変えて残す。確かめた後で自分で削除する。
# 例: pwsh -File scripts/move-data.ps1 -Target <大きいドライブのフォルダ>
# 移し先のドライブは、記録の間は接続したままにする。
param(
    [Parameter(Mandatory)]
    [string]$Target
)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$root = Split-Path -Parent $PSScriptRoot
$source = Join-Path $root 'data'
$keptName = "data.moved-$(Get-Date -Format yyyyMMdd)"
$kept = Join-Path $root $keptName
if ((Get-Item $source).Attributes -band [IO.FileAttributes]::ReparsePoint) {
    Write-Output 'data はすでに接続です。'
    exit 1
}
if (Test-Path $Target) { Write-Output "移し先がすでにあります: $Target"; exit 1 }
if (Test-Path $kept) { Write-Output "退避先がすでにあります: $kept"; exit 1 }

# この作業フォルダの仮想環境で動くアプリの処理
function Get-AppProcess {
    $venv = [regex]::Escape((Join-Path $root '.venv')).Replace('\\', '[\\/]')
    Get-CimInstance Win32_Process -Filter "Name like 'python%'" |
        Where-Object { $_.CommandLine -match "$venv.*-m\s+fx_trader\s" }
}
# 保存データをコピーする。robocopyの終了コードは8以上が失敗
function Copy-Data([string[]]$extra) {
    robocopy $source $Target /E /COPY:DAT /DCOPY:DAT /R:1 /W:2 /NFL /NDL /NP /NJH @extra |
        Out-String | Write-Output
    if ($LASTEXITCODE -ge 8) { throw "コピーに失敗しました: $LASTEXITCODE" }
}

$moved = $false
try {
    '取り込みと気配の記録を停止します'
    foreach ($command in 'backfill', 'backfill-bitflyer', 'backfill-fxcm') {
        & "$PSScriptRoot/stop-backfill.ps1" $command
    }
    & "$PSScriptRoot/stop-recorder.ps1"
    Start-Sleep -Seconds 3
    $left = @(Get-AppProcess | Where-Object { $_.CommandLine -notmatch 'record-book' })
    if ($left) { throw "停止していない処理があります: $($left.ProcessId -join ',')" }

    '本体をコピーします(板の記録は動かしたまま)'
    Copy-Data @('/XF', 'book.*', '/XD', 'pytest-tmp')

    '板の記録を停止して残りをコピーします'
    & "$PSScriptRoot/stop-book-recorder.ps1"
    Start-Sleep -Seconds 2
    if (Get-AppProcess) { throw '停止していない処理があります' }
    Copy-Data @('/XD', 'pytest-tmp')

    # 保存先の大きさが一致することを確かめてから切り替える
    foreach ($file in Get-ChildItem $source -File -Filter '*.sqlite3*') {
        $copy = Join-Path $Target $file.Name
        if (-not (Test-Path $copy) -or (Get-Item $copy).Length -ne $file.Length) {
            throw "大きさが一致しません: $($file.Name)"
        }
    }
    Rename-Item $source $keptName
    try {
        New-Item -ItemType Junction -Path $source -Target $Target | Out-Null
    } catch {
        Rename-Item $kept 'data'
        throw
    }
    $moved = $true
    "切り替えました: data -> $Target (元は $keptName)"
} finally {
    "記録を再開します (移動=$moved)"
    & "$PSScriptRoot/start-recorder.ps1"
    & "$PSScriptRoot/start-book-recorder.ps1"
    '取り込みは必要なものを start-backfill.ps1 で再開してください'
}
