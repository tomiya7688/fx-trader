# {
#   "責務": {"spread_profile": "GMO FXの1分足の気配から、銘柄別・時間帯別(UTC)のスプレッドの中央値(bp)を測り、config/spread_profile_gmo_fx.toml へ書く。費用を時間帯で置き換える測定の基準にする"},
#   "補足": [
#     "期間は2026-05-30〜2026-08-28(保留の前まで)。足の終値の買値・売値の差を、中値で割る",
#     "使い方: .venv/Scripts/python.exe scripts/research/spread_profile.py"
#   ]
# }
import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SYMS = ("USD_JPY", "EUR_JPY", "GBP_JPY", "AUD_JPY", "EUR_USD")


def main() -> None:
    con = sqlite3.connect(
        f"file:{(ROOT / 'data' / 'fx_trader.sqlite3').as_posix()}?mode=ro", uri=True
    )
    a = int(pd.Timestamp("2026-05-30").timestamp() * 1000)
    b = int(pd.Timestamp("2026-08-29").timestamp() * 1000)
    lines = [
        "# GMO FX 1分足の気配から測ったスプレッドの中央値(bp)。時間はUTC。scripts/research/spread_profile.py が作る",
        "# 期間 2026-05-30〜2026-08-28",
    ]
    for s in SYMS:
        df = pd.read_sql(
            "select start_ms, price_type, close from bars where source='gmo_fx' and symbol=? and timeframe='1m' and start_ms>=? and start_ms<?",
            con,
            params=(s, a, b),
        )
        p = (
            df.pivot_table(index="start_ms", columns="price_type", values="close", aggfunc="last")
            .astype(float)
            .dropna()
        )
        sp = (p["ask"] - p["bid"]) / ((p["ask"] + p["bid"]) / 2) * 1e4
        sp.index = pd.to_datetime(sp.index, unit="ms")
        h = sp.groupby(sp.index.hour).median()
        lines.append(f"\n[{s}]")
        lines.append(
            "median_bp = [" + ", ".join(f"{h.get(i, float('nan')):.2f}" for i in range(24)) + "]"
        )
    out = ROOT / "config" / "spread_profile_gmo_fx.toml"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
