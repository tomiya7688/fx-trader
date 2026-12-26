"""前向きの確認を毎日1コマンドで回す(記録の稼働と控えの確認、入力の取り込み、3規則と判定、決済日の窓、ペソ円キャリーの記録、配分器の仮想の口座、先行遅行の2本)。

手順は依存のグラフで、上流が失敗した手順は実行せず飛ばします(fx_trader/runtime/dag.py)。
実行: 作業コピーではなく data/ のあるリポジトリの直下で `.venv/Scripts/python.exe scripts/ops/daily_forward.py`。
終了コード: 全ての手順が成功なら0、1つでも失敗か飛ばしがあれば1。
状態と引き継ぎは results/ops/daily_status.json に残し、開始時の要約(scripts/knowledge.py brief)が表示します。
入力の取り込みは、GMOの公開の足、Binanceの公開の日次ファイル(約1日遅れ、1銘柄1日約11KB)、
Yahoo FinanceのVIXの日足、FREDの金利の2系列を読むだけです。
定期実行の登録は scripts/register-daily-forward.ps1。定期実行ではAIを呼びません。
設計: docs/ENGINEERING.md、docs/features/discovery-forward.md
"""

import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from fx_trader.runtime import dag

PY = sys.executable
METRICS = Path("data/binance_metrics/metrics")
STATUS = Path("results/ops/daily_status.json")
JUDGE = Path("results/discovery/disc3_forward_judge.json")
# 件数で1回だけ判定して固定する2つの判定(R47と円の天井の設計2節)
SETTLE = {
    "決済日の早い版": Path("results/flows/settle_early_judge.json"),
    "決済日の執行の費用": Path("results/flows/settle_cost_judge.json"),
}
XLAG = {r: Path(f"results/flows/xlag_forward_{r}.json") for r in ("rule2", "rule4")}
# 比率の日次ファイルは遅れて公開されるので、直近の数日を毎回見直す(保存済みは飛ばす)。
# 足の取り込みも直近だけにする(全期間を調べると、上場前の日まで1日ずつ問い合わせてしまう)
LOOKBACK_DAYS = 7
# 1つの手順の上限。タスク全体の上限(1時間)で切られる前に、失敗として記録する
NODE_TIMEOUT_S = 1500
BARS = "約定の足の取り込み"
RATIO = "ロング/ショート比の取り込み"
RULES = "3規則の前向き"
VIX = "VIXの取り込み"
RATES = "金利の取り込み"


# {
#   "責務": {"metrics_step": "保存済みの銘柄について、直近の日のロング/ショート比を取り込む節を作る"},
#   "引数": {"folder": "銘柄ごとの置き場", "today": "今日(UTC)"},
#   "戻り値": ["節。銘柄の置き場がなければNone"]
# }
def metrics_step(folder: Path, today: dt.date) -> dag.Node | None:
    symbols = sorted(p.name for p in folder.iterdir() if p.is_dir()) if folder.is_dir() else []
    if not symbols:
        return None
    cmd = (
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
    )
    return dag.Node(RATIO, (), cmd, 3)


# {
#   "責務": {"graph": "毎日の確認の節と依存を作る"},
#   "引数": {"metrics": "比率の置き場", "today": "今日(UTC)"},
#   "戻り値": ["節の一覧。比率の置き場がなければ比率の節はなく、3規則が不足を検出する"]
# }
def graph(metrics: Path, today: dt.date) -> list[dag.Node]:
    ratio = metrics_step(metrics, today)
    nodes = [
        dag.Node("記録の稼働", (), (PY, "scripts/ops/check_recorders.py"), 6),
        # 控えそのものは別のタスクで取る(約11分かかり、この確認の時間の上限を食うため)
        dag.Node("記録の控えの確認", (), (PY, "scripts/ops/backup_stores.py", "--check"), 3),
        dag.Node(BARS, (), (PY, "-m", "fx_trader", "backfill", "--days", str(LOOKBACK_DAYS)), 6),
        *([ratio] if ratio else []),
        dag.Node(
            RULES,
            (BARS, RATIO) if ratio else (BARS,),
            (
                PY,
                "scripts/research/disc3_forward_run.py",
                "--db",
                "data/fx_trader.sqlite3",
                "--metrics",
                metrics.as_posix(),
            ),
            8,
        ),
        dag.Node("局面仮説の判定", (RULES,), (PY, "scripts/research/disc3_forward_judge.py"), 8),
        # 決済日の窓は記録した気配だけを読むため、取り込みに依存しない。結果は追跡しないファイルへ書く
        dag.Node(
            "決済日の前向き",
            (),
            (
                PY,
                "scripts/research/flow_forward_run.py",
                "--db",
                "data/fx_trader.sqlite3",
                "--out",
                "results/flows/forward_daily.jsonl",
            ),
            9,
        ),
        # 40日に届くまでは日数だけを出し、最初の確定した判定は保存して固定する(R47)
        dag.Node(
            "決済日の早い版の日数",
            ("決済日の前向き",),
            (
                PY,
                "scripts/research/settle_early_run.py",
                "judge",
                "--records",
                "results/flows/forward_daily.jsonl",
            ),
            3,
        ),
        # 追加の滑りの中間判定。40日に届くまでは日数だけを出し、最初の確定した判定を固定する
        dag.Node(
            "決済日の執行の費用の日数",
            ("決済日の前向き",),
            (
                PY,
                "scripts/ops/settle_cost_judge.py",
                "--records",
                "results/flows/forward_daily.jsonl",
            ),
            3,
        ),
        dag.Node(
            VIX,
            (),
            (PY, "-m", "fx_trader", "backfill-yahoo", "--interval", "1d", "--symbol", "^VIX"),
            3,
        ),
        dag.Node(
            RATES,
            (),
            (
                PY,
                "-m",
                "fx_trader.sources.external_data",
                "--source",
                "fred",
                "--series",
                "IR3TIB01MXM156N,IR3TIB01JPM156N",
            ),
            3,
        ),
        # 金利の取り込みは依存に入れない。外部サービスの停止で記録と配分器が毎日飛ばされるのを防ぐため。
        # 金利が欠けたり184日以上古い時の判断は、記録の検査(carry-forward の input_problem)が行い、台帳へ書かない
        dag.Node(
            "ペソ円キャリーの記録",
            (BARS, VIX),
            (PY, "-m", "fx_trader", "carry-forward", "--rates-db", "data/external.sqlite3"),
            4,
        ),
        # 2つの記録を読むだけ。どちらかが失敗した日は、古い入力で数えないように飛ばす
        dag.Node(
            "配分器の前向き",
            ("ペソ円キャリーの記録", "決済日の前向き"),
            (PY, "scripts/ops/allocator_forward.py"),
            9,
        ),
        # 固定した模型を学び直して照合し、終わった取引だけを台帳へ足す(R44)
        dag.Node("急落後の反発の前向き", (BARS,), (PY, "scripts/research/xrp_forward_run.py"), 9),
    ]
    for r, out in XLAG.items():
        cmd = (
            PY,
            "scripts/research/flow_xlag_forward_run.py",
            "--records",
            "data/leadlag.sqlite3",
            "--db",
            "data/fx_trader.sqlite3",
            "--config",
            f"config/flow_xlag_forward_{r}.toml",
            "--out",
            out.as_posix(),
        )
        nodes.append(dag.Node(f"先行遅行 {r}", (BARS,), cmd, 6))
    # 持つ分(版B・1306.T)の前向きの記録。依存なしで自分で取り込むため、他の手順の失敗に影響されない
    nodes.append(dag.Node("持つ分の前向きの記録", (), (PY, "scripts/ops/holding_fx_forward.py"), 5))
    return nodes


# {
#   "責務": {"verdicts": "事前に固定した判定の今の状態を読む(書き換えない)"},
#   "引数": [],
#   "戻り値": ["{判定の名前: 状態}。読めないファイルは含めない"]
# }
def verdicts() -> dict:
    out = {}
    try:
        for rule, v in json.loads(JUDGE.read_text(encoding="utf-8")).items():
            out[rule] = v["state"]
    except OSError, ValueError, KeyError:
        pass
    for name, path in SETTLE.items():
        try:
            out[name] = json.loads(path.read_text(encoding="utf-8"))["state"]
        except OSError, ValueError, KeyError:
            pass
    for r, path in XLAG.items():
        try:
            s = json.loads(path.read_text(encoding="utf-8"))["status"]
            out[f"先行遅行 {r}"] = "停止" if s["stop"] else "通過" if s["pass"] else "継続"
        except OSError, ValueError, KeyError:
            pass
    return out


# {
#   "責務": {"run_node": "節の命令を実行し、末尾の行を表示して終了コードを返す"},
#   "引数": {"node": "節", "record": "節ごとの時間と末尾を書き込む辞書"},
#   "戻り値": ["終了コード。起動できなければ1"]
# }
def run_node(node: dag.Node, record: dict) -> int:
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}  # 子の出力の文字化けを防ぐ
    start = time.monotonic()
    try:
        r = subprocess.run(
            node.cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=NODE_TIMEOUT_S,
        )
        code, text = r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        code, text = 1, f"時間切れ: {NODE_TIMEOUT_S}秒を超えました"
    except OSError as e:  # 起動に失敗した節も失敗として数える
        code, text = 1, f"起動失敗: {e}"
    lines = text.strip().splitlines()
    shown = lines[-(node.tail if code == 0 else node.tail * 3) :]  # 失敗時は多めに出す
    print(f"== {node.name} (終了コード {code})")
    print(chr(10).join(shown))
    record[node.name] = {
        "code": code,
        "seconds": round(time.monotonic() - start),
        "tail": shown[-3:],
    }
    return code


# {
#   "責務": {"save": "実行の状態と引き継ぎを保存する"},
#   "引数": {"notes": "引き継ぎの行", "extra": "節の結果などの追加の項目"},
#   "戻り値": []
# }
def save(notes: list[str], **extra) -> None:
    body = {"ran_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"), "alerts": notes}
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    STATUS.write_text(json.dumps(body | extra, ensure_ascii=False, indent=1), encoding="utf-8")


# {
#   "責務": {"main": "グラフを実行し、状態と引き継ぎを保存する"},
#   "引数": [],
#   "戻り値": ["終了コード"]
# }
def main() -> int:
    if not Path("data").exists():
        print("data/ が見つかりません。データのあるリポジトリの直下で実行してください")
        return 1
    if sys.stdout:  # 定期実行(pythonw)には画面の出力がない
        sys.stdout.reconfigure(encoding="utf-8")
    # 途中で落ちた時に、前の成功の状態が残らないように、先に書く
    save(["実行が終わっていません(途中で停止した可能性があります)"])
    before = verdicts()
    record: dict = {}
    nodes = graph(METRICS, dt.datetime.now(dt.UTC).date())
    status = dag.run_graph(nodes, lambda n: run_node(n, record))
    after = verdicts()
    notes = dag.alerts(status, before, after)
    save(notes, status=status, nodes=record, verdicts=after)
    for line in notes:
        print(line)
    return 0 if all(v == "ok" for v in status.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
