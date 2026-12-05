"""XRPの`newC_xl`の流れに残る揺れが、日ごとの価格差の幅で説明できるかを調べます。

結果を見た後の分析です。気配の履歴がないので、価格差は約定の1分足から推定します
(Abdi と Ranaldo の2017年の推定量)。台帳と合否は変えません。
"""

import argparse
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.integration.residual_scale import abdi_ranaldo_bp, residual_sd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import regime_alloc_run as base_run  # noqa: E402
import stream_exposure_screen as screen  # noqa: E402

DAY_MS = 86_400_000
LIMIT = 1.2  # 建玉の重なりの確認で使った比の基準


# {
#   "責務": {"daily_features": "XRPの約定の1分足から、日ごとの推定の価格差と1分の高安の幅を作る"},
#   "引数": {"con": "価格のデータベース", "first": "最初の日番号", "last": "最後の日番号"},
#   "戻り値": {"table": "日番号を行にした spread_bp と range_bp"}
# }
def daily_features(con: sqlite3.Connection, first: int, last: int) -> pd.DataFrame:
    bars = pd.read_sql_query(
        "select start_ms, high, low, close from bars where source='gmo_crypto' "
        "and symbol in ('XRP','XRP_JPY') and timeframe='1m' and price_type='trade' "
        "and start_ms>=? and start_ms<? order by start_ms",
        con,
        params=(first * DAY_MS, (last + 1) * DAY_MS),
    ).drop_duplicates("start_ms")
    bars[["high", "low", "close"]] = bars[["high", "low", "close"]].astype(float)
    bars["day"] = bars.start_ms // DAY_MS
    rows = {}
    for day, t in bars.groupby("day"):
        rng = np.log(t.high.to_numpy() / t.low.to_numpy()) * 1e4
        rows[day] = {
            "spread_bp": abdi_ranaldo_bp(t.high.to_numpy(), t.low.to_numpy(), t.close.to_numpy()),
            "range_bp": float(rng.mean()),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


# {
#   "責務": {"main": "比が基準を超える流れで、説明の組ごとに残る揺れの比を保存する"},
#   "引数": [],
#   "戻り値": [],
#   "副作用": ["CSVを書きます", "標準出力へ表を書きます"]
# }
def main() -> None:
    ap = argparse.ArgumentParser(description="XRPの流れに残る揺れの原因")
    ap.add_argument("--folder", type=Path, default=Path("results/streams"))
    ap.add_argument("--db", type=Path, default=Path("data/fx_trader.sqlite3"))
    ap.add_argument(
        "--cause", type=Path, default=Path("results/integration/exposure_screen_newc_cause.csv")
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("results/integration/exposure_screen_newc_xrp_residual.csv"),
    )
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cause = pd.read_csv(args.cause)
    names = cause[cause.ratio_after_trades > LIMIT].stream.tolist()
    integrate = base_run.load_script("streams_integrate")
    full = pd.read_pickle(integrate.matrix_cache(args.folder, 200))  # 手元で作った控えだけを読む
    full = full[(full.index >= base_run.START) & (full.index <= base_run.CUT)]
    raw = pd.read_csv(args.folder / "newC_xl.csv.gz")
    con = sqlite3.connect(f"file:{args.db.as_posix()}?mode=ro", uri=True)
    asset = screen.asset_returns(con, "gmo_crypto", "XRP", "trade")
    feat = daily_features(con, base_run.START, base_run.CUT)
    con.close()
    rows = []
    for name in names:
        short = name.partition("|")[2]
        t = raw[raw.stream == short].set_index("day")
        x = full[name].dropna()
        d = pd.DataFrame({"pnl": x, "trades": t.trades.reindex(x.index)}).join(feat)
        d["asset"] = asset.reindex(d.index)
        d = d.dropna()
        base = float(d.asset.std())
        sets = {
            "trades": [d.trades],
            "trades_spread": [d.trades, d.trades * d.spread_bp],
            "trades_range": [d.trades, d.trades * d.range_bp],
            "trades_move": [d.trades, d.asset.abs()],
        }
        row = {"stream": name, "days": len(d), "ratio": float(d.pnl.std()) / base}
        for key, cols in sets.items():
            row[f"ratio_after_{key}"] = residual_sd(d.pnl.to_numpy(), np.column_stack(cols)) / base
        rows.append(row)
    out = pd.DataFrame(rows).round(3)
    out.to_csv(args.out, index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
