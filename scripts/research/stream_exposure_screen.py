"""流れの日の損益の揺れを、対象の銘柄の日の揺れと比べ、建玉が重なる疑いを洗い出します。

固定の建玉(流れごとに10万円)なら、1銘柄の流れの揺れは銘柄の揺れを大きく超えません。
比が大きい流れは、同時の建玉が1を超えるか、別の欠陥があります。
"""

import argparse
import re
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import regime_alloc_run as base_run  # noqa: E402
from fx_trader.integration.admissibility import apply_pool  # noqa: E402

COINS = ("BTC", "ETH", "XRP", "SOL", "DOGE", "LTC")
PAIRS = ("USD_JPY", "EUR_JPY", "GBP_JPY", "AUD_JPY", "NZD_JPY", "CAD_JPY")


# {
#   "責務": {"asset_returns": "銘柄の取引日ごとの対数の騰落(bp)を返す"},
#   "引数": {"con": "価格のデータベース", "source": "出所", "symbol": "銘柄", "price_type": "価格の種類"},
#   "戻り値": {"returns": "日番号を索引にした騰落(足がなければ空)"}
# }
def asset_returns(con, source: str, symbol: str, price_type: str) -> pd.Series:
    rows = con.execute(
        "select (start_ms+7200000)/86400000 d, cast(close as real), max(start_ms) from bars "
        "where source=? and symbol=? and price_type=? and timeframe='1m' "
        "and start_ms>=? and start_ms<? group by d order by d",
        (
            source,
            symbol,
            price_type,
            (base_run.START - 5) * base_run.DAY_MS,
            (base_run.CUT + 1) * base_run.DAY_MS,
        ),
    ).fetchall()
    s = pd.Series({d: c for d, c, _ in rows}, dtype=float)
    return np.log(s).diff() * 1e4


# {
#   "責務": {"single_asset": "流れの名前が指す銘柄が1つだけなら、それを返す"},
#   "引数": {"name": "束|流れ の名前"},
#   "戻り値": {"asset": "銘柄名。0個か2個以上ならNone"}
# }
def single_asset(name: str):
    stream = name.partition("|")[2]
    found = [p for p in PAIRS if p in stream]
    for p in found:
        stream = stream.replace(p, " ")
    tokens = re.split(r"[^A-Za-z]+", stream)
    found += [c for c in COINS for t in tokens if t in (c, f"gmo{c}", f"cb{c}")]
    return found[0] if len(set(found)) == 1 else None


# {
#   "責務": {"main": "版の流れごとの揺れの比と1日の最大の取引数を保存し、束ごとの要約を表示する"},
#   "引数": [],
#   "戻り値": [],
#   "副作用": ["CSVを書きます", "標準出力へ要約を書きます"]
# }
def main() -> None:
    ap = argparse.ArgumentParser(description="流れの建玉の重なりの洗い出し")
    ap.add_argument("--folder", type=Path, default=Path("results/streams"))
    ap.add_argument("--db", type=Path, default=Path("data/fx_trader.sqlite3"))
    ap.add_argument("--pool", choices=("clean", "strict"), default="clean")
    ap.add_argument("--out", type=Path, default=Path("results/integration"))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    integrate = base_run.load_script("streams_integrate")
    con = sqlite3.connect(f"file:{args.db.as_posix()}?mode=ro", uri=True)
    assets = {c: asset_returns(con, "gmo_crypto", c, "trade") for c in COINS}
    for coin, symbol in (("BTC", "BTC_JPY"), ("ETH", "ETH_JPY")):
        if assets[coin].empty:
            assets[coin] = asset_returns(con, "gmo_crypto", symbol, "trade")
    assets.update({p: asset_returns(con, "fxcm", p, "bid") for p in PAIRS})
    con.close()
    full = pd.read_pickle(integrate.matrix_cache(args.folder, 200))  # 手元で作った控えだけを読む
    full = apply_pool(full, args.pool)
    full = full[(full.index >= base_run.START) & (full.index <= base_run.CUT)]
    rows = []
    for name in full.columns:
        asset = single_asset(name)
        x = full[name].dropna()
        if asset is None or len(x) < 60:
            continue
        a = assets[asset].reindex(x.index).dropna()
        if len(a) < 60:
            continue
        rows.append((name, asset, len(x), float(x.std()), float(a.std()), float(x.std() / a.std())))
    out = pd.DataFrame(rows, columns=["stream", "asset", "days", "sd_bp", "asset_sd_bp", "ratio"])
    args.out.mkdir(parents=True, exist_ok=True)
    out.round(3).to_csv(args.out / f"exposure_screen_{args.pool}.csv", index=False)
    out["bundle"] = out["stream"].str.split("|").str[0]
    g = out.groupby("bundle")["ratio"]
    summary = pd.DataFrame(
        {
            "n": g.size(),
            "median": g.median(),
            "max": g.max(),
            "over_1.2": g.apply(lambda r: int((r > 1.2).sum())),
        }
    )
    print(f"対象 {len(out)}/{full.shape[1]}本(1銘柄で60日以上)")
    print(summary[summary["max"] > 1.2].sort_values("max", ascending=False).round(2).to_string())


if __name__ == "__main__":
    main()
