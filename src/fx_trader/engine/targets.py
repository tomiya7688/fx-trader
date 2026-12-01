# {
#   "責務": {"targets": "目的変数を作る。翌日(取引日t)の暗号資産・円クロスの収益・符号・実現変動と、損益の流れの翌日の損益・勝ち負け"},
#   "補足": ["目的変数は取引日tの行に置く。特徴は(t-1日まで)なので、特徴→目的変数が『翌日の予測』になる", "符号と勝ち負けは+1/-1(0や無取引はNaN)。実現変動は対数"]
# }
import numpy as np
import pandas as pd

from fx_trader.engine.catalog import SeriesSpec

ASSET_NAMES = ("fx:", "crypto:")
MIN_TARGET_OBS = 250


# {
#   "責務": {"_on_cal": "観測日の列を暦の格子(cal)の同じ日に置く(補間しない)"},
#   "引数": {"s": "Series(index=日)", "cal": "日の配列"}, "戻り値": {"arr": "float32の配列"}
# }
def _on_cal(s: pd.Series, cal: np.ndarray) -> np.ndarray:
    s = s[~s.index.duplicated(keep="last")]
    return s.reindex(cal).to_numpy(dtype=np.float32)


# {
#   "責務": {"build_targets": "資産(円クロス・暗号資産)の収益・符号・実現変動、損益の流れの損益・勝ち負けを作る"},
#   "引数": {"specs": "SeriesSpecの一覧", "daily": "{系列名: 日足}", "cal": "暦の日の番号"},
#   "戻り値": {"targets": "{目的変数名: float32配列(len(cal))}"}
# }
def build_targets(
    specs: list[SeriesSpec], daily: dict[str, pd.DataFrame], cal: np.ndarray
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for sp in specs:
        df = daily.get(sp.name)
        if df is None or not sp.usable:
            continue
        df = df.dropna(subset=["close"])
        if sp.kind == "price" and sp.name.startswith(ASSET_NAMES) and len(df) >= MIN_TARGET_OBS:
            r = np.log(df.close.where(df.close > 0)).diff()
            out[f"T:{sp.name}:ret"] = _on_cal(r, cal)
            out[f"T:{sp.name}:sign"] = _on_cal(np.sign(r).replace(0, np.nan), cal)
            rv = df.rv if df.rv.notna().sum() > MIN_TARGET_OBS else None
            if rv is None and df.high.notna().sum() > MIN_TARGET_OBS:
                rv = np.log(df.high / df.low).where(df.low > 0) / (2 * np.sqrt(np.log(2)))
            if rv is not None:
                out[f"T:{sp.name}:lrv"] = _on_cal(np.log(rv.where(rv > 0)), cal)
        elif sp.kind == "pnl" and df.close.notna().sum() >= MIN_TARGET_OBS:
            out[f"T:{sp.name}:pnl"] = _on_cal(df.close, cal)
            out[f"T:{sp.name}:win"] = _on_cal(np.sign(df.close).replace(0, np.nan), cal)
    return out
