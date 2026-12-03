"""前向きの確認を毎日1コマンドで回す(記録の稼働確認、入力の取り込み、3規則、先行遅行の2本)。

実行: 作業コピーではなく data/ のあるリポジトリの直下で `.venv/Scripts/python.exe scripts/ops/daily_forward.py`。
終了コード: 全ての手順が0なら0、1つでも失敗したら1(失敗した手順名を最後に出す)。
入力の取り込みは、GMOの公開の足と、Binanceの公開の日次ファイル(約1日遅れ、1銘柄1日約11KB)を読むだけです。
入力が古いままなら、3規則の手順が終了コード1になります。
設計: docs/features/discovery-forward.md、docs/workflow/next.md
"""

import datetime as dt
import os
import subprocess
import sys
from pathlib import Path

PY = sys.executable
METRICS = Path("data/binance_metrics/metrics")
# 比率の日次ファイルは遅れて公開されるので、直近の数日を毎回見直す(保存済みは飛ばす)。
# 足の取り込みも直近だけにする(全期間を調べると、上場前の日まで1日ずつ問い合わせてしまう)
LOOKBACK_DAYS = 7
# 手順名 → コマンド。出力の上限を絞るため、各手順の末尾の行だけを表示する
STEPS: list[tuple[str, list[str], int]] = [
    ("記録の稼働", [PY, "scripts/ops/check_recorders.py"], 6),
    (
        "約定の足の取り込み",
        [PY, "-m", "fx_trader", "backfill", "--days", str(LOOKBACK_DAYS)],
        6,
    ),
    (
        "3規則の前向き",
        [
            PY,
            "scripts/research/disc3_forward_run.py",
            "--db",
            "data/fx_trader.sqlite3",
            "--metrics",
            "data/binance_metrics/metrics",
        ],
        8,
    ),
    ("局面仮説の判定", [PY, "scripts/research/disc3_forward_judge.py"], 8),
    *[
        (
            f"先行遅行 {r}",
            [
                PY,
                "scripts/research/flow_xlag_forward_run.py",
                "--records",
                "data/leadlag.sqlite3",
                "--db",
                "data/fx_trader.sqlite3",
                "--config",
                f"config/flow_xlag_forward_{r}.toml",
                "--out",
                f"results/flows/xlag_forward_{r}.json",
            ],
            6,
        )
        for r in ("rule2", "rule4")
    ],
]


# {
#   "責務": {"metrics_step": "保存済みの銘柄について、直近の日のロング/ショート比を取り込む手順を作る"},
#   "引数": {"folder": "銘柄ごとの置き場", "today": "今日(UTC)"},
#   "戻り値": ["(手順名, コマンド, 表示する行数)。銘柄の置き場がなければNone"]
# }
def metrics_step(folder: Path, today: dt.date) -> tuple[str, list[str], int] | None:
    symbols = sorted(p.name for p in folder.iterdir() if p.is_dir()) if folder.is_dir() else []
    if not symbols:
        return None
    cmd = [
        PY,
        "scripts/collect/binance_metrics.py",
        "--out",
        folder.parent.as_posix(),
        "--start",
        str(today - dt.timedelta(days=LOOKBACK_DAYS)),
        "--end",
        str(today - dt.timedelta(days=1)),
        "--symbols",
        *symbols,
    ]
    return ("ロング/ショート比の取り込み", cmd, 3)


# {
#   "責務": {"main": "前向きの確認の各手順を順に実行し、末尾の行と終了コードを表示する"},
#   "処理": ["手順ごとにサブプロセスで実行", "出力の末尾だけを表示", "失敗した手順を集める"],
#   "引数": [],
#   "戻り値": []
# }
def main() -> int:
    if not Path("data").exists():
        print("data/ が見つかりません。データのあるリポジトリの直下で実行してください")
        return 1
    sys.stdout.reconfigure(encoding="utf-8")
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}  # 子の出力の文字化けを防ぐ
    failed = []
    metrics = metrics_step(METRICS, dt.datetime.now(dt.UTC).date())
    # 取り込みは3規則の前に置く
    steps = STEPS[:2] + ([metrics] if metrics else []) + STEPS[2:]
    for name, cmd, tail in steps:
        try:
            r = subprocess.run(
                cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env
            )
        except OSError as e:  # 起動に失敗した手順も失敗として数え、後続を続ける
            print(f"== {name} (起動失敗: {e})")
            failed.append(name)
            continue
        print(f"== {name} (終了コード {r.returncode})")
        lines = (r.stdout + r.stderr).strip().splitlines()
        shown = lines[-(tail if r.returncode == 0 else tail * 3) :]  # 失敗時は多めに出す
        print(chr(10).join(shown))
        if r.returncode != 0:
            failed.append(name)
    if failed:
        print("失敗: " + "、".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
