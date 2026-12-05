#!/usr/bin/env bash
# 作業開始時に、クラウドとローカルのブランチを同期する(Linux/クラウド用。ローカルは sync-start.ps1)。
# 手順: 取得 → 相手の側の進み具合と、両側が触ったファイルを表示 → 衝突しなければ取り込む。
# 使い方: bash scripts/sync-start.sh [--check] [--base ブランチ]
#   --check  取り込まず、報告だけにする
#   --base   取り込む相手のブランチ(省略時: 今がクラウドのブランチならorigin/main、mainなら最新のクラウドのブランチ)
# 終了コード: 0=最新か取り込み済み、10=遅れているが取り込まなかった、20=衝突、30=作業ツリーが汚れている
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"

check_only=0
base=""
while [ $# -gt 0 ]; do
  case "$1" in
    --check) check_only=1 ;;
    --base) shift; base="${1:-}"
      [ -n "$base" ] || { echo "--base には値が必要です" >&2; exit 2; } ;;
    *) echo "知らない引数です: $1" >&2; exit 2 ;;
  esac
  shift
done

# 開始時の確認(--check)では、先に作業の前の要約(恒常の指示、今の版、次の仕事、足りない部品)を出す
if [ "$check_only" = 1 ]; then
  python_bin=".venv/Scripts/python.exe"
  [ -x "$python_bin" ] || python_bin=".venv/bin/python"
  [ -x "$python_bin" ] || python_bin=$(command -v python3 || command -v python)
  "$python_bin" scripts/knowledge.py brief || echo "要約を出せませんでした: python scripts/knowledge.py brief"
fi

git fetch --quiet origin || { echo "取得に失敗しました。ネットワークと権限を確認してください" >&2; exit 2; }
current=$(git rev-parse --abbrev-ref HEAD)

if [ -z "$base" ]; then
  case "$current" in
    main|master)
      # ローカル側: 最新のクラウドのブランチを相手にする
      base=$(git for-each-ref --sort=-committerdate --format='%(refname:short)' 'refs/remotes/origin/ccr-*' 'refs/remotes/origin/claude/*' | grep -v 'cloud-common-rules' | head -n 1)
      ;;
    *) base="origin/main" ;;
  esac
fi
if [ -z "$base" ] || ! git rev-parse --verify --quiet "$base" > /dev/null; then
  echo "取り込む相手のブランチが見つかりません: ${base:-なし}" >&2; exit 2
fi

read -r behind ahead < <(git rev-list --left-right --count "$base"...HEAD)
echo "== 同期の状況 =="
echo "今のブランチ: $current"
echo "相手: $base (相手にだけあるコミット $behind 件、こちらにだけあるコミット $ahead 件)"

if [ "$behind" -eq 0 ]; then
  echo "相手の変更は、すべて取り込み済みです。"
  echo "作業の宣言は python scripts/worklog.py claims で確認してください(担当の決まりは docs/workflow/roles.md)。"
  exit 0
fi

mb=$(git merge-base HEAD "$base")
echo
echo "== 相手の最近の変更 (最大15件) =="
git log --format='%h %an %ad %s' --date=short "$mb..$base" | head -n 15
echo
echo "== 両側が触ったファイル(衝突しやすい) =="
comm -12 <(git diff --name-only "$mb" HEAD | sort) <(git diff --name-only "$mb" "$base" | sort) | head -n 60
echo
echo "== 相手側の作業の宣言 =="
git grep -l "状態: 作業中" "$base" -- docs/workflow/claims/ 2>/dev/null | head -n 40 || echo "(宣言なし)"

if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  echo
  echo "作業ツリーに未コミットの変更があります。コミットかstashをしてから、もう一度実行してください。" >&2
  exit 30
fi

echo
if out=$(git merge-tree --write-tree --name-only HEAD "$base" 2>&1); then
  echo "衝突は見つかりませんでした(取り込める状態です)。"
  if [ "$check_only" -eq 1 ]; then
    echo "--check なので取り込みません。取り込むには --check を外して実行します。"
    exit 10
  fi
  git merge --no-edit "$base" && echo "取り込みました。" && exit 0
  exit 20
else
  echo "衝突が見つかりました。取り込む前に、次のファイルを確認してください:"
  printf '%s\n' "$out" | tail -n +2 | grep -v '^$' | grep -v '^Auto-merging' | head -n 60
  echo "取り込む手順: git merge $base で衝突を直し、片方の機能を残す方針は docs/workflow/cloud-local-sync.md の「衝突の直し方」に従います。"
  exit 20
fi
