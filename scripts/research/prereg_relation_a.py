# {
#   "責務": {"prereg_relation_a": "事前登録した規則A(円クロスの急な動き→暗号資産の次の1時間)を、固定した条件で評価する。期間を引数で切り、前向きの期間と過去の再現を分けて出す"},
#   "補足": [
#     "規則は docs/features/prereg-relations.md に固定。条件を変えない: 円クロス=AUD_JPY/GBP_JPY(中値)、z=1時間の変化/過去168時間の標準偏差(最小72)、|z|>2、足の終わりで判断、次の足の始値で建て同じ足の終値で決済",
#     "2つの円クロスが同時に条件を満たす時は、|z|が大きいほうの向きを使う。銘柄は BTC/ETH/XRP",
#     "前向きの評価には、先にキャッシュを作り直す(raw_cache.py)。2026-08-29以降は過去の分析には使わず、--start 以降の前向きの評価にだけ使う",
#     "使い方: python scripts/research/prereg_relation_a.py --start 2026-12-04 [--end YYYY-MM-DD]"
#   ]
# }
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.analysis.inference_overfit import hac_tstat

CACHE = Path("E:/program_files/soft/claude/tmp/fx_cache")
HOLDOUT = pd.Timestamp("2026-08-29")
COSTS_BP = (4.0, 8.0)


# {
#   "責務": {"load": "キャッシュのnpzから時間足の1列を読む"},
#   "引数": {"name": "ファイル名", "col": "列(o/h/l/c)"},
#   "戻り値": {"s": "UTC時刻を添字にした系列"}
# }
def load(name: str, col: str) -> pd.Series:
    d = np.load(CACHE / name)
    return pd.Series(d[col], index=pd.to_datetime(d["t"], unit="ms"))


# {
#   "責務": {"fx_z": "円クロス1本の1時間の変化のz値を作る(過去の窓だけ)"},
#   "引数": {"sym": "FX銘柄", "full": "時間軸"},
#   "戻り値": {"z": "z値の系列"}
# }
def fx_z(sym: str, full: pd.DatetimeIndex) -> pd.Series:
    b, a = load(f"fxcm_{sym}_bid_1h.npz", "c"), load(f"fxcm_{sym}_ask_1h.npz", "c")
    idx = b.index.intersection(a.index)
    lg = np.log(((b[idx] + a[idx]) / 2).reindex(full))
    r = lg.diff()
    return r / r.rolling(168, min_periods=72).std().shift(1)


# {
#   "責務": {"evaluate": "期間[start,end)で規則Aの取引を作り、費用別の成績を出す"},
#   "引数": {"start": "開始", "end": "終了"},
#   "戻り値": {"rows": "銘柄ごとの結果の辞書のリスト"}
# }
def evaluate(start: pd.Timestamp, end: pd.Timestamp) -> list[dict]:
    t0 = pd.Timestamp("2021-04-01")
    last = min(end, pd.Timestamp.utcnow().tz_localize(None).floor("h"))
    full = pd.date_range(t0, last - pd.Timedelta(hours=1), freq="h")
    za, zg = fx_z("AUD_JPY", full), fx_z("GBP_JPY", full)
    z = za.where(za.abs() >= zg.abs().fillna(0), zg)
    sig = np.sign(z).where(z.abs() > 2.0)
    out = []
    for sym in ("BTC_JPY", "ETH_JPY", "XRP_JPY"):
        try:
            o = load(f"gmo_crypto_{sym}_trade_1h.npz", "o").reindex(full)
            c = load(f"gmo_crypto_{sym}_trade_1h.npz", "c").reindex(full)
        except FileNotFoundError:
            continue
        # 判断は足tの終わり、建てるのは足t+1の始値、決済はその足の終値
        gross = np.log(c / o).shift(-1) * 1e4 * sig
        # 取引の発生時刻は判断の足tの1時間後
        m = gross.dropna()
        m = m[(m.index + pd.Timedelta(hours=1) >= start) & (m.index + pd.Timedelta(hours=1) < end)]
        if len(m) < 5:
            out.append({"symbol": sym, "n": int(len(m))})
            continue
        row = {
            "symbol": sym,
            "n": int(len(m)),
            "hit": round(float((m > 0).mean()), 4),
            "gross_bp": round(float(m.mean()), 2),
        }
        for cost in COSTS_BP:
            x = m - cost
            ht = hac_tstat(x.to_numpy(), lags=1)
            row[f"net_bp_cost{int(cost)}"] = round(float(x.mean()), 2)
            row[f"win_cost{int(cost)}"] = round(float((x > 0).mean()), 4)
            row[f"t_cost{int(cost)}"] = round(float(ht["t"]), 2)
        out.append(row)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-12-04")
    ap.add_argument("--end", default="2100-01-01")
    args = ap.parse_args()
    start, end = pd.Timestamp(args.start), pd.Timestamp(args.end)
    # 過去の再現(参考): 保留の前まで
    print("過去の再現(2021-04〜2026-08-28):")
    for r in evaluate(pd.Timestamp("2021-04-01"), HOLDOUT):
        print(" ", r)
    print(f"前向き({args.start}〜):")
    for r in evaluate(start, end):
        print(" ", r)


if __name__ == "__main__":
    main()
