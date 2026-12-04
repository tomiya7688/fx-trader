"""GMOコインの外国為替FXの1分足(買値と売値)から、銘柄×日本時間の時の価格差(bp)を測り、固定の表を書く。

入力: 価格の保存先の bars(source='gmo_fx'、timeframe='1m'、price_type が bid と ask)の始値。
始値は同じ分の最初の気配で、価格差は (売値−買値)÷中値(bp)、往復で1回分の費用です。
出力: config/spread_profile_gmo_fx_jst.toml。期間は config/stream_money_table.toml の [carry_spread] が正本です。
使い方: 記録のあるリポジトリの直下で、--db に価格の保存先を渡す。
"""

import argparse
import sqlite3
import sys
import tomllib
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spread_profile_gmo_leverage import MIN_COUNT, hourly_profile  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
QUERY = (
    "select start_ms, cast(open as real) as open from bars where source='gmo_fx' and symbol=?"
    " and timeframe='1m' and price_type=? and start_ms>=? and start_ms<?"
)


# {
#   "責務": {"render": "表をTOMLの本文にする"},
#   "引数": {"profiles": "銘柄ごとの表", "after": "期間の始め", "before": "期間の終わり(含まない)"},
#   "戻り値": ["本文"]
# }
def render(profiles: dict, after: str, before: str) -> str:
    lines = [
        "# GMOコインの外国為替FXの価格差(bp、中値比)。銘柄×日本時間の時(0時から23時の順)。",
        "# scripts/research/spread_profile_gmo_fx_bars.py が1分足の買値と売値の始値から作る。手で直さない。",
        f"# 期間 {after} 〜 {before}(UTC、終わりは含まない)。",
        f"# 値が{MIN_COUNT}件に満たない時は nan にします。",
        "version = 1",
        f'first_utc = "{after}"',
        f'before_utc = "{before}"',
    ]
    for symbol, row in profiles.items():
        lines.append(f"\n[symbols.{symbol}]")
        for key in ("median_bp", "p75_bp"):
            lines.append(f"{key} = [" + ", ".join(f"{v:.3f}" for v in row[key]) + "]")
        lines.append("count = [" + ", ".join(str(v) for v in row["count"]) + "]")
    return "\n".join(lines) + "\n"


# {
#   "責務": {"main": "手数料表にあるFXの銘柄の1分足を読み、固定の表を書いて要約を表示する"},
#   "処理": ["銘柄ごとに読み取り専用で買値と売値を読み、同じ分で結ぶ", "記録のない銘柄は載せない", "書いた本文を読み戻して確かめる"],
#   "引数": [],
#   "戻り値": ["終了コード(1銘柄も測れなければ1)"],
#   "副作用": {"ファイル": "--out の表を書く"}
# }
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=Path("data/fx_trader.sqlite3"))
    ap.add_argument("--out", type=Path, default=ROOT / "config" / "spread_profile_gmo_fx_jst.toml")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    read = lambda name: tomllib.loads((ROOT / "config" / name).read_text(encoding="utf-8"))  # noqa: E731
    period = read("stream_money_table.toml")["carry_spread"]
    a, b = (int(pd.Timestamp(period[k], tz="UTC").value // 10**6) for k in ("after", "before"))
    profiles = {}
    with closing(sqlite3.connect(f"file:{args.db.resolve().as_posix()}?mode=ro", uri=True)) as con:
        for symbol in read("gmo_symbols.toml")["fx_fee_oneway_bp"]:
            bid, ask = (
                pd.read_sql(QUERY, con, params=(symbol, kind, a, b)) for kind in ("bid", "ask")
            )
            both = bid.merge(ask, on="start_ms", suffixes=("_bid", "_ask"))
            if both.empty:
                print(f"{symbol}: 記録がありません")
                continue
            profiles[symbol] = hourly_profile(both["start_ms"], both["open_bid"], both["open_ask"])
            med = np.array(profiles[symbol]["median_bp"])
            print(
                f"{symbol}: {len(both)}分、日本時間1時の中央値 {med[1]:.3f}bp、欠けた時 {int(np.isnan(med).sum())}"
            )
    if not profiles:
        return 1
    body = render(profiles, period["after"], period["before"])
    tomllib.loads(body)
    args.out.write_text(body, encoding="utf-8", newline="\n")
    print(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
