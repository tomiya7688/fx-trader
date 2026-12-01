# ruff: noqa: E501
# {
#   "責務": {"rel_fx_extract": "FXCMの1分足から、日ごとの決まった時刻(UTC 22:00=日本時間7:00、23:55、00:55)の売値・買値を取り出し、CSVにする(関係の測定の入力)"},
#   "補足": ["使い方: PYTHONPATH=src nice -n 10 python3 scripts/research/rel_fx_extract.py", "点の検索のみ(主キーに沿う)。データベースは読み取り専用で開く", "出力: data/relcat/fx_{ペア}.csv の列 t_ms,bid,ask(時刻は足の開始。直後5分以内の最初の足)"]
# }
import csv
import sqlite3
from pathlib import Path

DB = "file:data/fx_trader.sqlite3?mode=ro"
PAIRS = ["USD_JPY", "AUD_JPY", "CAD_JPY", "EUR_JPY"]
DAY = 86_400_000
START = 1_325_376_000_000  # 2012-01-01
END = 1_795_000_000_000
# 1日の中の取り出し時刻(UTCの0時からのミリ秒)
OFFSETS = {
    "USD_JPY": [0 * 3600_000 + 55 * 60_000, 22 * 3600_000, 23 * 3600_000 + 55 * 60_000],
    "AUD_JPY": [22 * 3600_000],
    "CAD_JPY": [22 * 3600_000],
    "EUR_JPY": [22 * 3600_000],
}


# {
#   "責務": {"px": "ある時刻以降5分以内で最初の足の始値を、売値・買値で返す"},
#   "引数": {"c": "接続", "sym": "ペア", "t": "時刻ms", "pt": "bid/ask"},
#   "戻り値": {"price": "始値、無ければ None"}
# }
def px(c, sym, t, pt):
    r = c.execute(
        "select open from bars where source='fxcm' and symbol=? and timeframe='1m' and price_type=? and start_ms>=? and start_ms<? order by start_ms limit 1",
        (sym, pt, t, t + 300_000),
    ).fetchone()
    return float(r[0]) if r else None


# {
#   "責務": {"main": "全ペアの全日を順に取り出してCSVへ書く"},
#   "戻り値": {"code": "0"}, "副作用": ["CSVを書く"]
# }
def main() -> int:
    c = sqlite3.connect(DB, uri=True)
    for sym in PAIRS:
        rows = []
        d0 = START // DAY * DAY
        for d in range(d0, END, DAY):
            for off in OFFSETS[sym]:
                t = d + off
                b = px(c, sym, t, "bid")
                if b is None:
                    continue
                a = px(c, sym, t, "ask")
                rows.append((t, b, a if a is not None else b))
        with Path(f"data/relcat/fx_{sym}.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t_ms", "bid", "ask"])
            w.writerows(rows)
        print(sym, len(rows), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
