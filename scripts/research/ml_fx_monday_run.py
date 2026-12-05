"""生成の処理がない流れ ml:fx_rank_gbm_wf が、FXCMの5組で作り直せるかと、月曜の偏りを測ります(事後の分析)。

日の区切りは既定でUTCの日付で、--day-start-hours で前倒しできます。値は買値と売値の中値です。2026-08-29以後の行は使いません。
設計は docs/features/stream-reverse.md。
"""

import argparse
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.integration.stream_reverse import closest_gap, sunday_rows_by_us_dst

SYMBOLS = ("AUD_JPY", "EUR_JPY", "EUR_USD", "GBP_JPY", "USD_JPY")
STREAM = "ml:fx_rank_gbm_wf"
CUT = 20693  # 2026-08-28
START = 19600  # 2023-08-31
YEN_PER_BP = 10.0  # 固定の建玉10万円
DAY_MS = 86_400_000
HELD = 3  # 流れの取引数で一番多い値


# {
#   "責務": {"load_daily": "流れの日ごとに、最初の1分足の始値と最後の1分足の終値の中値を読む"},
#   "引数": {"db": "為替の1分足のデータベース", "days": "流れの日",
#     "start_hours": "日の始まりを、UTCの0時より何時間前にするか"},
#   "戻り値": {"open": "日×組の始値", "close": "日×組の終値"}
# }
def load_daily(db: Path, days, start_hours: int = 0) -> tuple:
    con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    sql = (
        "select cast({col} as real) from bars where source='fxcm' and symbol=? and timeframe='1m' "
        "and price_type=? and start_ms>=? and start_ms<? order by start_ms {way} limit 1"
    )
    out = {k: np.full((len(days), len(SYMBOLS)), np.nan) for k in ("open", "close")}
    for i, day in enumerate(days):
        start = int(day) * DAY_MS - start_hours * 3_600_000
        span = (start, start + DAY_MS)
        for j, s in enumerate(SYMBOLS):
            for key, way in (("open", "asc"), ("close", "desc")):
                got = [
                    con.execute(sql.format(col=key, way=way), (s, side, *span)).fetchone()
                    for side in ("bid", "ask")
                ]
                if all(got):
                    out[key][i, j] = (got[0][0] + got[1][0]) / 2
    con.close()
    return out["open"], out["close"]


# {
#   "責務": {"describe": "取引した日の本数、平均、標準偏差、勝った日の割合、固定の建玉10万円の円を返す"},
#   "引数": {"pnl": "日の損益(bp)"},
#   "戻り値": {"row": "要約の辞書"}
# }
def describe(pnl) -> dict:
    return {
        "days": int(len(pnl)),
        "mean_bp": round(float(pnl.mean()), 2),
        "std_bp": round(float(pnl.std(ddof=1)), 2),
        "win_rate": round(float((pnl > 0).mean()), 3),
        "yen": round(float(pnl.sum() * YEN_PER_BP)),
    }


# {
#   "責務": {"main": "作り直せるかを、日を並べ替えた対照と比べ、月曜を前の行の曜日と値動きの大きさで分ける"},
#   "引数": [],
#   "戻り値": [],
#   "副作用": ["JSONを書きます", "標準出力へ要約を書きます"]
# }
def main() -> None:
    ap = argparse.ArgumentParser(description="為替の順位の模型の流れの逆読みと月曜の分解")
    ap.add_argument("--db", type=Path, required=True)
    ap.add_argument("--stream", type=Path, default=Path("results/streams/ml_walkforward.csv"))
    ap.add_argument("--out", type=Path, default=Path("results/analysis/ml_fx_monday.json"))
    ap.add_argument("--day-start-hours", type=int, default=0)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    table = pd.read_csv(args.stream)
    t = table[(table.stream == STREAM) & (table.day <= CUT)]
    days, pnl, trades = t.day.to_numpy(), t.pnl_bp.to_numpy(), t.trades.to_numpy()
    opened, closed = load_daily(args.db, days, args.day_start_hours)
    lo, lc = np.log(opened) * 1e4, np.log(closed) * 1e4
    nan = np.full((1, len(SYMBOLS)), np.nan)
    prev_close = np.vstack([nan, lc[:-1]])
    definitions = {
        "close_to_close": lc - prev_close,
        "open_to_close": lc - lo,
        "open_to_next_open": np.vstack([lo[1:], nan]) - lo,
        "next_close_to_close": np.vstack([lc[1:] - lc[:-1], nan]),
    }
    dates = pd.to_datetime(days, unit="D")
    weekday = dates.dayofweek.to_numpy()
    rng = np.random.default_rng(0)
    report = {
        "days": int(len(days)),
        "day_start_hours": args.day_start_hours,
        "sunday_rows": sunday_rows_by_us_dst(days),
        "reconstruct": {},
    }
    held = (trades == HELD) & (weekday != 6)
    for name, r in definitions.items():
        real = closest_gap(pnl[held], r[held], HELD)
        shuffled = closest_gap(rng.permutation(pnl[held]), r[held], HELD)
        keep = np.isfinite(real)
        report["reconstruct"][name] = {
            "days": int(keep.sum()),
            "median_gap_bp": round(float(np.median(real[keep])), 3),
            "within_0.01bp": round(float((real[keep] < 0.01).mean()), 4),
            "shuffled_median_gap_bp": round(float(np.nanmedian(shuffled)), 3),
            "shuffled_within_0.01bp": round(
                float((shuffled[np.isfinite(shuffled)] < 0.01).mean()), 4
            ),
        }
    traded = trades > 0
    before = np.r_[0, np.diff(days)]
    for label, sel in (("full", days >= days[0]), ("eval", days >= START)):
        monday = traded & sel & (weekday == 0)
        report[label] = {
            "monday": describe(pnl[monday]),
            "tuesday_to_friday": describe(pnl[traded & sel & (weekday >= 1) & (weekday <= 4)]),
            "monday_after_sunday_row": describe(pnl[monday & (before == 1)]),
            "monday_after_friday_row": describe(pnl[monday & (before == 3)]),
        }
    report["monday_by_year"] = {
        int(y): describe(pnl[traded & (weekday == 0) & (dates.year == y)])
        for y in sorted(set(dates.year[traded & (weekday == 0)]))
    }
    # 日曜の行がある月曜で、損益の大きさがどの区間の値動きの大きさと一緒に動くか
    i = np.flatnonzero(traded & (weekday == 0) & (before == 1))
    i = i[i >= 2]
    spans = {
        "friday_close_to_sunday_close": lc[i - 1] - lc[i - 2],
        "sunday_close_to_monday_close": lc[i] - lc[i - 1],
    }
    report["monday_size_correlation"] = {}
    for name, x in spans.items():
        size = np.abs(x).mean(axis=1)
        keep = np.isfinite(size)
        report["monday_size_correlation"][name] = round(
            float(np.corrcoef(pnl[i][keep], size[keep])[0, 1]), 3
        )
    # 週末の値の飛びの向きに、金曜の引けから月曜の引けまで乗る規則(実際には金曜の引けで建てられない)
    gap = lc[i - 1] - lc[i - 2]
    follow = (np.sign(gap) * (lc[i] - lc[i - 2])).mean(axis=1)
    later = (np.sign(gap) * (lc[i] - lc[i - 1])).mean(axis=1)
    report["gap_rules"] = {
        "follow_gap_from_friday_close": describe(follow[np.isfinite(follow)]),
        "follow_gap_from_sunday_close": describe(later[np.isfinite(later)]),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
