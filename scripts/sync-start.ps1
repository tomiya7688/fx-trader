# 作業開始時に、クラウドとローカルのブランチを同期する(ローカル/Windows用。クラウドは sync-start.sh)。
# 手順: 取得 → 相手の側の進み具合と、両側が触ったファイルを表示 → 衝突しなければ取り込む。
# 使い方: pwsh scripts/sync-start.ps1 [-Check] [-Base ブランチ]
#   -Check  取り込まず、報告だけにする
#   -Base   取り込む相手のブランチ(省略時: 今がmainなら最新のクラウドのブランチ、他ならorigin/main)
# 終了コード: 0=最新か取り込み済み、10=遅れているが取り込まなかった、20=衝突、30=作業ツリーが汚れている
param([switch]$Check, [string]$Base = "")
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [Text.Encoding]::UTF8
# {
#   "責務": {"Stop-Sync": "理由を表示して、指定の終了コードで終える(Write-Errorは終了コードが1になる)"},
#   "引数": {"text": "理由", "code": "終了コード"},
#   "戻り値": []
# }
function Stop-Sync([string]$text, [int]$code) { [Console]::Error.WriteLine($text); exit $code }
Set-Location (git rev-parse --show-toplevel)

git fetch --quiet origin
if ($LASTEXITCODE -ne 0) { Stop-Sync "取得に失敗しました。ネットワークと権限を確認してください" 2 }
$current = (git rev-parse --abbrev-ref HEAD).Trim()

if (-not $Base) {
    if ($current -in @("main", "master")) {
        $Base = (git for-each-ref --sort=-committerdate --format='%(refname:short)' 'refs/remotes/origin/ccr-*' 'refs/remotes/origin/claude/*' |
            Where-Object { $_ -notmatch "cloud-common-rules" } | Select-Object -First 1)
    } else {
        $Base = "origin/main"
    }
}
if (-not $Base) { Stop-Sync "取り込む相手のブランチが見つかりません" 2 }
git rev-parse --verify --quiet $Base | Out-Null
if ($LASTEXITCODE -ne 0) { Stop-Sync "取り込む相手のブランチが見つかりません: $Base" 2 }

$counts = (git rev-list --left-right --count "$Base...HEAD").Trim() -split "\s+"
$behind = [int]$counts[0]; $ahead = [int]$counts[1]
Write-Host "== 同期の状況 =="
Write-Host "今のブランチ: $current"
Write-Host "相手: $Base (相手にだけあるコミット $behind 件、こちらにだけあるコミット $ahead 件)"

if ($behind -eq 0) {
    Write-Host "相手の変更は、すべて取り込み済みです。"
    Write-Host "作業の宣言は python scripts/worklog.py claims で確認してください(担当の決まりは docs/workflow/roles.md)。"
    exit 0
}

$mb = (git merge-base HEAD $Base).Trim()
Write-Host ""
Write-Host "== 相手の最近の変更 (最大15件) =="
git log --format='%h %an %ad %s' --date=short "$mb..$Base" | Select-Object -First 15
Write-Host ""
Write-Host "== 両側が触ったファイル(衝突しやすい) =="
$mine = git diff --name-only $mb HEAD
$theirs = git diff --name-only $mb $Base
$mine | Where-Object { $theirs -contains $_ } | Select-Object -First 60
Write-Host ""
Write-Host "== 相手側の作業の宣言 =="
$active = git grep -l "状態: 作業中" $Base -- docs/workflow/claims/ 2>$null
if ($LASTEXITCODE -eq 0 -and $active) { $active | Select-Object -First 40 } else { Write-Host "(宣言なし)" }

if (git status --porcelain --untracked-files=no) {
    Write-Host ""
    Stop-Sync "作業ツリーに未コミットの変更があります。コミットかstashをしてから、もう一度実行してください。" 30
}

Write-Host ""
$out = git merge-tree --write-tree --name-only HEAD $Base 2>&1
if ($LASTEXITCODE -eq 0) {
    Write-Host "衝突は見つかりませんでした(取り込める状態です)。"
    if ($Check) { Write-Host "-Check なので取り込みません。取り込むには -Check を外して実行します。"; exit 10 }
    git merge --no-edit $Base
    if ($LASTEXITCODE -eq 0) { Write-Host "取り込みました。"; exit 0 }
    exit 20
} else {
    Write-Host "衝突が見つかりました。取り込む前に、次のファイルを確認してください:"
    $out | Select-Object -Skip 1 | Where-Object { $_ -and $_ -notmatch "^Auto-merging" } | Select-Object -First 60
    Write-Host "手順は docs/workflow/cloud-local-sync.md の「衝突の直し方」に従います。"
    exit 20
}
