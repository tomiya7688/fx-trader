# {
#   "責務": {"command": "先行遅行の記録(record-leadlag)と模擬(leadlag-sim)のコマンド"},
#   "補足": ["設計は docs/features/lead-lag.md です"]
# }
import argparse
import asyncio
import json
import logging
import sqlite3
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path
from typing import Any

import numpy as np

from fx_trader import respawn
from fx_trader.leadlag.feeds import DEFAULT_PAIRS
from fx_trader.leadlag.recorder import run_recorder
from fx_trader.leadlag.resources import limit_to_one_core_low_priority
from fx_trader.leadlag.sim import PairResult, Summary, build_market, evaluate_pair
from fx_trader.leadlag.store import LeadLagStore
from fx_trader.locks import AlreadyRunning, single_instance

# 記録の保存先の既定。足の保存先とは別のファイル
DEFAULT_DB = Path("data/leadlag.sqlite3")


# {
#   "責務": {"_pairs": "引数の組の指定を読む"},
#   "処理": ["GMOの銘柄=Binanceの銘柄 をカンマ区切りで読む", "空なら既定の組にする"],
#   "引数": {"text": "BTC_JPY=BTCUSDT,ETH_JPY=ETHUSDT の形。空ならNone"},
#   "戻り値": {"pairs": "GMOコインの銘柄からBinanceの銘柄への対応"},
#   "エラー": {"ArgumentTypeError": "=のない指定がある"}
# }
def _pairs(text: str | None) -> dict[str, str]:
    if not text:
        return dict(DEFAULT_PAIRS)
    pairs: dict[str, str] = {}
    for part in text.split(","):
        if "=" not in part:
            raise argparse.ArgumentTypeError(f"GMOの銘柄=Binanceの銘柄 の形にしてください: {part}")
        gmo, lead = part.split("=", 1)
        pairs[gmo.strip()] = lead.strip().upper()
    return pairs


# {
#   "責務": {"_ms_list": "カンマ区切りのミリ秒の列を読む"},
#   "処理": ["整数にする"],
#   "引数": {"text": "200,1000,2000 の形"},
#   "戻り値": {"values": "ミリ秒の列"}
# }
def _ms_list(text: str) -> list[int]:
    return [int(part) for part in text.split(",") if part.strip()]


# {
#   "責務": {"add_parser": "record-leadlag と leadlag-sim のコマンドを登録する"},
#   "処理": ["2つのコマンドと引数を足し、動かす関数を結ぶ"],
#   "引数": {"commands": "argparseのサブコマンドの登録先"},
#   "戻り値": []
# }
def add_parser(commands: Any) -> None:
    record = commands.add_parser(
        "record-leadlag",
        help="Binanceの約定とGMOコインの証拠金の板・約定を、受け取った時刻つきで記録し続ける",
    )
    record.add_argument("--db", type=Path, default=DEFAULT_DB, help="保存先")
    record.add_argument("--pairs", default=None, help="GMOの銘柄=Binanceの銘柄,...(既定は4組)")
    record.add_argument("--hours", type=float, default=None, help="記録する時間。既定は止めるまで")
    record.add_argument("--bucket-ms", type=int, default=100, help="Binanceの約定を束ねる区切り")
    record.add_argument(
        "--silence-s",
        type=float,
        default=120.0,
        help="実データがこの秒数届かない接続は切ってつなぎ直す(既定120)",
    )
    record.set_defaults(run=_record)

    sim = commands.add_parser(
        "leadlag-sim",
        help="記録した先行遅行を遅れと気配で模擬し、前半で選んだ条件を後半で1回判定する",
    )
    sim.add_argument("--db", type=Path, default=DEFAULT_DB, help="記録の保存先")
    sim.add_argument("--pairs", default=None, help="GMOの銘柄=Binanceの銘柄,...(既定は4組)")
    sim.add_argument(
        "--split",
        default=None,
        help="前半と後半の境目(日本時間の日付 YYYY-MM-DD)。既定は記録の期間の真ん中",
    )
    sim.add_argument(
        "--latency-ms", type=int, default=500, help="合図から約定までの想定の遅れ(ミリ秒)"
    )
    sim.add_argument(
        "--sensitivity-ms",
        type=_ms_list,
        default=[200, 1000, 2000],
        help="遅れの感度を見る値(カンマ区切り、ミリ秒)。選びには使わない",
    )
    sim.add_argument("--notional-yen", type=float, default=200_000, help="1回の注文の金額(円)")
    sim.add_argument(
        "--fee-rate", type=float, default=0.0, help="片道の手数料の割合(証拠金取引は0)"
    )
    sim.add_argument("--step-ms", type=int, default=100, help="格子の間隔(ミリ秒)")
    sim.add_argument("--json", default=None, help="結果を書くJSONファイル(-は標準出力)")
    sim.set_defaults(run=_sim)


# {
#   "責務": {"_setup_log": "画面と、日ごとに切り替えるファイルへログを残す"},
#   "処理": ["ログのフォルダを作る", "ファイルと、画面があれば画面を出力先にする"],
#   "引数": {"path": "ログファイル"},
#   "戻り値": [],
#   "副作用": {"logging": "全体のログの設定を変える"}
# }
def _setup_log(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handlers: list[logging.Handler] = [
        TimedRotatingFileHandler(path, when="midnight", backupCount=14, encoding="utf-8")
    ]
    if sys.stderr is not None:
        handlers.append(logging.StreamHandler())
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=handlers
    )
    logging.getLogger("websockets").setLevel(logging.WARNING)


# {
#   "責務": {"_record": "先行遅行の記録を動かす"},
#   "処理": [
#     "保存先の横にもログを残す", "資源を1コア・優先度を低くする", "同じ記録の鍵を取る",
#     "保存先を開く", "指定の時間か止めるまで記録する",
#     "最後の数を表示する", "保存先が壊れて止まった場合は、鍵を放してから新しいプロセスに入れ替える"
#   ],
#   "引数": {"context": "実行の情報(入れ替えに引数を使う)", "args": "引数"},
#   "戻り値": {"code": "0。二重起動は2"},
#   "副作用": {"保存先": "行を足す", "通信": "公開の配信へつなぐ", "ロック": "leadlag.lockを取る"},
#   "エラー": {"AlreadyRunning": "同じ記録が実行中(画面に出して2を返す)"}
# }
def _record(context: Any, args: argparse.Namespace) -> int:
    pairs = _pairs(args.pairs)
    duration = None if args.hours is None else args.hours * 3600
    _setup_log(args.db.parent / "logs" / "leadlag-run.log")
    limit_to_one_core_low_priority()
    log = logging.getLogger("fx_trader.leadlag")
    try:
        with single_instance(args.db.parent / "leadlag.lock"):
            with LeadLagStore(args.db) as store:
                stats = asyncio.run(
                    run_recorder(
                        store,
                        pairs,
                        duration_s=duration,
                        bucket_ms=args.bucket_ms,
                        progress=log.info,
                        silence_s=args.silence_s,
                    )
                )
    except AlreadyRunning:
        print("先行遅行の記録は既に実行中です")
        return 2
    except KeyboardInterrupt:
        print("止めました")
        return 0
    except sqlite3.OperationalError as error:
        if not respawn.is_storage_failure(error):
            raise
        log.exception("先行遅行の記録を保存できません")
        respawn.replace_process(args.db.parent, context.argv)
        return 0
    print(
        f"区切り {stats.ticks} 気配 {stats.tops} 約定 {stats.fills} "
        f"保存 {stats.written} つなぎ直し {stats.reconnects}"
    )
    return 0


# {
#   "責務": {"_split_ms": "前半と後半の境目を決める"},
#   "処理": ["日付があれば日本時間のその日の0時", "なければ記録の期間の真ん中"],
#   "引数": {"text": "日付の文字。Noneなら真ん中", "span": "記録の期間"},
#   "戻り値": {"ms": "境目の時刻"}
# }
def _split_ms(text: str | None, span: tuple[int, int]) -> int:
    if text is None:
        return (span[0] + span[1]) // 2
    day = datetime.fromisoformat(text).replace(tzinfo=UTC)
    return int(day.timestamp() * 1000) - 9 * 3_600_000


# {
#   "責務": {"_fmt_summary": "成績を1行の文字にする"},
#   "処理": ["件数、平均、t値、勝率、勝ちの日、円を並べる"],
#   "引数": {"summary": "成績。Noneなら-"},
#   "戻り値": {"text": "表示の文字"}
# }
def _fmt_summary(summary: Summary | None) -> str:
    if summary is None or summary.n == 0:
        return "取引なし"
    return (
        f"{summary.n}件 平均{summary.mean_bp:+.2f}bp t={summary.t:+.2f} 勝率{summary.hit:.0%} "
        f"日{summary.days} 勝ちの日{summary.win_days:.0%} 合計{summary.yen_total:+,.0f}円 "
        f"日平均{summary.yen_per_day:+,.0f}円 最悪の日{summary.worst_day_yen:+,.0f}円 "
        f"数量不足{summary.thin_ratio:.0%}"
    )


# {
#   "責務": {"_latency_line": "配信元の時刻から受け取りまでの遅れの分布を1行にする"},
#   "処理": ["中央値と90%点と99%点を出す"],
#   "引数": {"label": "表の名前", "values": "遅れ(ミリ秒)"},
#   "戻り値": {"text": "表示の文字"}
# }
def _latency_line(label: str, values: list[int]) -> str:
    if not values:
        return f"{label}: 記録なし"
    arr = np.asarray(values)
    p50, p90, p99 = np.percentile(arr, [50, 90, 99])
    return f"{label}: 中央値{p50:.0f}ms 90%点{p90:.0f}ms 99%点{p99:.0f}ms({len(arr)}行)"


# {
#   "責務": {"_sim": "記録を読み、組ごとに前半で選んで後半で判定し、表示する"},
#   "処理": [
#     "記録の期間と境目を決める",
#     "受け取りの遅れの分布を表示する",
#     "組ごとに系列をそろえ、evaluate_pairで判定する",
#     "結果を表示し、--jsonがあれば書く"
#   ],
#   "引数": {"context": "実行の情報(使わない)", "args": "引数"},
#   "戻り値": {"code": "成功は0、記録がなければ1"},
#   "副作用": {"ファイル": "--jsonのファイルを書く"},
#   "補足": ["判定は組の数で補正します。後半を見た後に条件を変えて判定し直さないこと"]
# }
def _sim(context: Any, args: argparse.Namespace) -> int:
    pairs = _pairs(args.pairs)
    with LeadLagStore(args.db) as store:
        span = store.span()
        if span is None:
            print("記録がありません", file=sys.stderr)
            return 1
        split = _split_ms(args.split, span)
        print(
            f"記録 {datetime.fromtimestamp(span[0] / 1000, UTC):%Y-%m-%d %H:%M}"
            f" から {datetime.fromtimestamp(span[1] / 1000, UTC):%Y-%m-%d %H:%M}(UTC)、"
            f"境目 {datetime.fromtimestamp(split / 1000, UTC):%Y-%m-%d %H:%M}(UTC)"
        )
        print(_latency_line("Binanceの受け取りの遅れ", store.latency_samples("ticks")))
        print(_latency_line("GMOコインの受け取りの遅れ", store.latency_samples("tops")))
        results: list[PairResult] = []
        for gmo, lead in pairs.items():
            market = build_market(
                store.read_ticks(lead, span[0], span[1] + 1),
                store.read_tops(gmo, span[0], span[1] + 1),
                step_ms=args.step_ms,
            )
            if market is None:
                print(f"{gmo}: 記録が足りません")
                continue
            spread_bp = np.median((market.ask - market.bid) / market.bid)[()] * 1e4
            print(f"{gmo}: 気配の差の中央値 {spread_bp:.2f}bp")
            results.append(
                evaluate_pair(
                    gmo,
                    market,
                    split,
                    latency_ms=args.latency_ms,
                    sensitivity_ms=args.sensitivity_ms,
                    notional_yen=args.notional_yen,
                    fee_rate=args.fee_rate,
                    trials=len(pairs),
                    step_ms=args.step_ms,
                )
            )
    for result in results:
        print(f"\n== {result.symbol}")
        if result.chosen is None:
            print("  前半で30件以上の条件がありません")
            continue
        print(f"  選んだ条件: {result.chosen.label()}")
        print(f"  前半(選び): {_fmt_summary(result.select)}")
        verdict = "通過" if result.passed else "不通過"
        print(
            f"  後半(判定 {verdict}、要るt値 {result.required_t:.2f}): {_fmt_summary(result.judge)}"
        )
        for latency, summary in result.sensitivity.items():
            print(f"  遅れ{latency}msの後半(参考): {_fmt_summary(summary)}")
    if args.json:
        payload = [
            {
                "symbol": result.symbol,
                "chosen": None if result.chosen is None else asdict(result.chosen),
                "select": None if result.select is None else asdict(result.select),
                "judge": None if result.judge is None else asdict(result.judge),
                "sensitivity": {str(k): asdict(v) for k, v in result.sensitivity.items()},
                "passed": result.passed,
                "required_t": result.required_t,
            }
            for result in results
        ]
        text = json.dumps(payload, ensure_ascii=False, indent=2)
        if args.json == "-":
            print(text)
        else:
            Path(args.json).write_text(text, encoding="utf-8")
    return 0
