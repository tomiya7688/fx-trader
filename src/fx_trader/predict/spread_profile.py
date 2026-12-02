# {
#   "責務": {"spread_profile": "記録した気配のスプレッドを、時刻・曜日・発表の前後で集計する"},
#   "補足": [
#     "費用の表(spread_percentile)と模擬の費用が、実際の場の値に合うかを確かめる集計です",
#     "値は中値に対するbp(1万分の1)です。曜日と時は日本時間です",
#     "設計: docs/features/fx-pro-review.md のFX9とD3"
#   ]
# }
import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from fx_trader.models import MINUTE_MS

_JST_MS = 9 * 3_600_000
_DAY_MS = 24 * 3_600_000
_WEEKDAYS = ("月", "火", "水", "木", "金", "土", "日")


# {
#   "責務": {"_stats": "スプレッドのbpの配列の、件数・平均・中央値・90%点を返す"},
#   "引数": {"bp": "bpの配列"},
#   "戻り値": {"stats": "count、mean、median、p90の辞書。空なら件数0だけ"}
# }
def _stats(bp: np.ndarray) -> dict[str, float]:
    if bp.size == 0:
        return {"count": 0}
    return {
        "count": int(bp.size),
        "mean": float(np.mean(bp)),
        "median": float(np.median(bp)),
        "p90": float(np.percentile(bp, 90)),
    }


# {
#   "責務": {"spread_profile": "1分足の気配から、スプレッドの分布を分けて集計する"},
#   "処理": [
#     "スプレッドを中値で割ってbpにする。中値かスプレッドが正でない足は除く",
#     "全体、日本時間の時ごと、曜日ごと、曜日×時ごとに集計する",
#     "暦があれば、発表の前後window_min分の中と外に分けて集計する"
#   ],
#   "引数": {
#     "ts_ms": "足の開始のUTCエポックミリ秒", "mid": "中値", "spread": "スプレッド(価格)",
#     "events": "指標の発表の一覧(events.calendar.Event)。Noneは分けない",
#     "window_min": "発表の前後の分"
#   },
#   "戻り値": {"profile": "all、by_hour、by_weekday、by_weekday_hour、events の辞書"}
# }
def spread_profile(
    ts_ms: np.ndarray,
    mid: np.ndarray,
    spread: np.ndarray,
    events: Sequence[Any] | None = None,
    window_min: int = 30,
) -> dict[str, Any]:
    ts = np.asarray(ts_ms, dtype=np.int64)
    mid = np.asarray(mid, dtype=np.float64)
    spread = np.asarray(spread, dtype=np.float64)
    keep = np.isfinite(mid) & np.isfinite(spread) & (mid > 0) & (spread > 0)
    ts, bp = ts[keep], spread[keep] / mid[keep] * 1e4
    local = ts + _JST_MS
    hour = local % _DAY_MS // 3_600_000
    # 1970-01-01は木曜なので、3を足すと月曜が0になる
    weekday = (local // _DAY_MS + 3) % 7
    profile: dict[str, Any] = {
        "all": _stats(bp),
        "by_hour": {int(h): _stats(bp[hour == h]) for h in range(24) if (hour == h).any()},
        "by_weekday": {
            _WEEKDAYS[d]: _stats(bp[weekday == d]) for d in range(7) if (weekday == d).any()
        },
        "by_weekday_hour": {
            f"{_WEEKDAYS[d]}{h:02d}": _stats(bp[(weekday == d) & (hour == h)])
            for d in range(7)
            for h in range(24)
            if ((weekday == d) & (hour == h)).any()
        },
    }
    if events is not None:
        from fx_trader.events.calendar import event_mask

        near = event_mask(ts, events, window_min, window_min)
        profile["events"] = {
            "window_min": window_min,
            "near": _stats(bp[near]),
            "away": _stats(bp[~near]),
        }
    return profile


# {
#   "責務": {"add_parser": "コマンド spread-profile を登録する"},
#   "引数": {"subparsers": "argparseのサブコマンドの集まり"},
#   "戻り値": {"parser": "登録したパーサー"}
# }
def add_parser(subparsers: Any) -> argparse.ArgumentParser:
    parser = subparsers.add_parser(
        "spread-profile", help="記録した気配のスプレッドを、時刻・曜日・指標の前後で集計する"
    )
    parser.add_argument("--source", default="gmo_fx", help="取得元(既定gmo_fx)")
    parser.add_argument("--symbol", required=True, help="銘柄(例 USD_JPY)")
    parser.add_argument("--days", type=int, default=90, help="直近の何日を使うか(既定90)")
    parser.add_argument(
        "--events", default="config/events/calendar.csv", help="指標の暦のCSV。空なら分けない"
    )
    parser.add_argument("--window-min", type=int, default=30, help="発表の前後の分(既定30)")
    parser.add_argument("--json", default=None, help="結果のJSONの書き出し先")
    parser.set_defaults(run=_run)
    return parser


# {
#   "責務": {"_run": "保存先の気配の足を読み、集計を表示する"},
#   "処理": [
#     "直近の日数の、買値と売値がそろう足だけを読む",
#     "暦があれば読み、集計して、全体・時ごと・発表の前後を表示する"
#   ],
#   "引数": {"context": "コマンドの共通の状態", "args": "引数"},
#   "戻り値": {"code": "成功は0、足がなければ1"},
#   "副作用": {"ファイル": "--jsonのファイルを書く"}
# }
def _run(context: Any, args: argparse.Namespace) -> int:
    from fx_trader.predict.series import load_series
    from fx_trader.storage import Store

    end_ms = int(context.now_ms())
    start_ms = end_ms - args.days * _DAY_MS
    with Store(context.config.db_path) as store:
        series = load_series(
            store, args.source, args.symbol, start_ms, end_ms - MINUTE_MS + 1, quotes_only=True
        )
    if not len(series.ts_ms):
        print(f"気配の足がありません: {args.source} {args.symbol}")
        return 1
    events = None
    if args.events and Path(args.events).exists():
        from fx_trader.events.calendar import load_events

        events = load_events(args.events)
    profile = spread_profile(series.ts_ms, series.close, series.spread, events, args.window_min)
    whole = profile["all"]
    print(
        f"{args.source} {args.symbol} 直近{args.days}日 {whole['count']}本: "
        f"平均{whole['mean']:.3f}bp 中央{whole['median']:.3f}bp 90%点{whole['p90']:.3f}bp"
    )
    for hour, row in profile["by_hour"].items():
        print(f"  {hour:02d}時 {row['count']:>7}本 中央{row['median']:.3f} 90%点{row['p90']:.3f}")
    if "events" in profile and profile["events"]["near"]["count"]:
        near, away = profile["events"]["near"], profile["events"]["away"]
        print(
            f"  発表の前後{args.window_min}分: 中央{near['median']:.3f} 90%点{near['p90']:.3f}"
            f"(それ以外 中央{away['median']:.3f} 90%点{away['p90']:.3f})"
        )
    if args.json:
        Path(args.json).write_text(json.dumps(profile, ensure_ascii=False, indent=2), "utf-8")
    return 0
