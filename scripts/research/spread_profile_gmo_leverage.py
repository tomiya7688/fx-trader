"""GMOコインのレバレッジ暗号資産の気配の記録から、銘柄×日本時間の時の価格差(bp)を測り、固定の表を書く。

入力: data/book.sqlite3 の book_rows(source='gmo_crypto'、銘柄は XXX_JPY のレバレッジ)。
価格差: (売値−買値)÷中値(bp)。往復で1回分の費用です。
出力: config/spread_profile_gmo_leverage.toml。期間を固定したい時は --after / --before(UTC)を指定します。
使い方: 記録のあるリポジトリの直下で実行し、--out にこの設定の場所を渡す。
"""

import argparse
import sqlite3
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HOUR_MS = 3_600_000
# 1つの時の値に必要な気配の数。足りない時は欠け(nan)にして、費用の側で保守側を置く
MIN_COUNT = 30


# {
#   "責務": {"hourly_profile": "気配の列から、日本時間の時ごとの価格差の中央値・75%点・件数を返す"},
#   "処理": ["買値が正で売値が買値より高い行だけを使う", "価格差を中値で割ってbpにする", "件数が足りない時は欠けにする"],
#   "引数": {"ts_ms": "時刻(ms)", "bid": "買値", "ask": "売値", "min_count": "必要な件数"},
#   "戻り値": ["median_bp、p75_bp、count の各24個の列"]
# }
def hourly_profile(ts_ms, bid, ask, min_count: int = MIN_COUNT) -> dict[str, list]:
    ts = np.asarray(ts_ms, dtype=np.int64)
    bid = np.asarray(bid, dtype=np.float64)
    ask = np.asarray(ask, dtype=np.float64)
    keep = np.isfinite(bid) & np.isfinite(ask) & (bid > 0) & (ask > bid)
    bp = (ask[keep] - bid[keep]) / ((ask[keep] + bid[keep]) / 2) * 1e4
    hour = (ts[keep] // HOUR_MS + 9) % 24
    out: dict[str, list] = {"median_bp": [], "p75_bp": [], "count": []}
    for h in range(24):
        found = bp[hour == h]
        enough = len(found) >= min_count
        out["median_bp"].append(float(np.median(found)) if enough else float("nan"))
        out["p75_bp"].append(float(np.percentile(found, 75)) if enough else float("nan"))
        out["count"].append(int(len(found)))
    return out


# {
#   "責務": {"render": "表をTOMLの本文にする"},
#   "引数": {"profiles": "銘柄ごとの表", "first": "最初の気配の時刻(UTC)", "last": "最後の気配の時刻(UTC)"},
#   "戻り値": ["本文"]
# }
def render(profiles: dict, first: str, last: str) -> str:
    lines = [
        "# GMOコインのレバレッジ暗号資産の価格差(bp、中値比)。銘柄×日本時間の時(0時から23時の順)。",
        "# scripts/research/spread_profile_gmo_leverage.py が data/book.sqlite3 から作る。手で直さない。",
        f"# 期間 {first} 〜 {last} (UTC)。約1週間の短い標本です。",
        f"# 気配が{MIN_COUNT}件に満たない時は nan にします。",
        "version = 1",
        f'first_utc = "{first}"',
        f'last_utc = "{last}"',
    ]
    for symbol, row in profiles.items():
        lines.append(f"\n[symbols.{symbol}]")
        for key in ("median_bp", "p75_bp"):
            lines.append(f"{key} = [" + ", ".join(f"{v:.2f}" for v in row[key]) + "]")
        lines.append("count = [" + ", ".join(str(v) for v in row["count"]) + "]")
    return "\n".join(lines) + "\n"


# {
#   "責務": {"main": "手数料の表にある銘柄の気配を読み、固定の表を書いて要約を表示する"},
#   "処理": ["銘柄ごとに読み取り専用で気配を読む", "記録のない銘柄は表に載せない", "書いた本文を読み戻して確かめる"],
#   "引数": [],
#   "戻り値": ["終了コード(1銘柄も測れなければ1)"],
#   "副作用": {"ファイル": "--out の表を書く"}
# }
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=Path("data/book.sqlite3"))
    ap.add_argument(
        "--out", type=Path, default=ROOT / "config" / "spread_profile_gmo_leverage.toml"
    )
    ap.add_argument("--after", default="2026-11-28")
    ap.add_argument("--before", default="2026-12-05")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    symbols = tomllib.loads((ROOT / "config" / "gmo_symbols.toml").read_text(encoding="utf-8"))[
        "fee_oneway_bp"
    ]
    a = int(pd.Timestamp(args.after, tz="UTC").value // 10**6)
    b = int(pd.Timestamp(args.before, tz="UTC").value // 10**6)
    con = sqlite3.connect(f"file:{args.db.resolve().as_posix()}?mode=ro", uri=True)
    profiles, first, last = {}, b, a
    for symbol in symbols:
        df = pd.read_sql(
            "select ts_ms, bid, ask from book_rows"
            " where source='gmo_crypto' and symbol=? and ts_ms>=? and ts_ms<?",
            con,
            params=(f"{symbol}_JPY", a, b),
        )
        if df.empty:
            print(f"{symbol}: 気配の記録がありません")
            continue
        profiles[symbol] = hourly_profile(df["ts_ms"], df["bid"], df["ask"])
        first, last = min(first, int(df["ts_ms"].min())), max(last, int(df["ts_ms"].max()))
        med = np.array(profiles[symbol]["median_bp"])
        print(
            f"{symbol}: {len(df)}件、時の中央値の中央 {np.nanmedian(med):.2f}bp"
            f"(最小 {np.nanmin(med):.2f}、最大 {np.nanmax(med):.2f})、欠けた時 {int(np.isnan(med).sum())}"
        )
    con.close()
    if not profiles:
        return 1
    stamp = lambda ms: pd.Timestamp(ms, unit="ms").strftime("%Y-%m-%d %H:%M")  # noqa: E731
    body = render(profiles, stamp(first), stamp(last))
    tomllib.loads(body)
    args.out.write_text(body, encoding="utf-8", newline="\n")
    print(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
