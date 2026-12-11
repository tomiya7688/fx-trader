# {
#   "責務": {"pair_compat": "原油5日逆張り(C4)と株の大陽線逆張り(C3)が補い合うか(日々の費用後損益の相関)を、発見の期間だけで測る"},
#   "補足": [
#     "2026-08-29以降は使わない(CUTOFF)。測定の土台は main の catalog_run / catalog_macro を読み込んで再利用する",
#     "使い方: python -I scripts/research/pair_compat.py",
#     "結果: results/discovery/pair_compat.json"
#   ]
# }
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.analysis.inference_overfit import hac_tstat

# 使ってよい最後の日の翌日(これ以降は読まない)
CUTOFF = pd.Timestamp("2026-08-29")
MAIN_ROOT = Path("E:/projects/fx_trader")
OUT = Path(__file__).resolve().parents[2] / "results" / "discovery" / "pair_compat.json"
HOLD = 5
LAGS = 5
# 記録(catalog_run_equity_h.json)が使った5銘柄。main の読み込みは後で12銘柄に増えたため、ここで揃える
RECORD_SYMBOLS = ["1306.T", "1321.T", "IWM", "QQQ", "SPY"]


# {
#   "責務": {"_load": "main の測定コードをファイルの場所から読み込む"},
#   "処理": ["指定の場所からモジュールを作って実行する"],
#   "引数": {"name": "モジュール名", "rel": "main からの相対パス"},
#   "戻り値": {"mod": "読み込んだモジュール"}
# }
def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, MAIN_ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# {
#   "責務": {"daily_net": "位置の表から、銘柄平均の費用後損益(bp/日、1/保有日で重ねた値)を日ごとに作る"},
#   "処理": ["翌日の始値で建て保有日目の終値で決済", "費用を引く", "銘柄平均を保有日で割る"],
#   "引数": {"pos": "日×銘柄の位置(-1/0/+1)", "o": "始値", "c": "終値", "costs": "往復費用bp", "hold": "保有日数"},
#   "戻り値": {"day": "建てた日だけの系列(建てない日は欠け)"}
# }
def daily_net(pos: pd.DataFrame, o, c, costs: pd.Series, hold: int) -> pd.Series:
    ret = np.log(c.shift(-(hold - 1)) / o) * 1e4
    p = pos.shift(1).where(lambda x: x != 0)
    net = p * ret - costs.to_numpy()[None, :]
    return (net.mean(axis=1, skipna=True) / hold).dropna()


# {
#   "責務": {"corr": "2つの系列のピアソン相関を返す"},
#   "処理": ["同じ長さの配列として相関行列から取る"],
#   "引数": {"a": "系列A", "b": "系列B"},
#   "戻り値": {"r": "相関(分散0ならNaN)"}
# }
def corr(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


# {
#   "責務": {"describe": "日の損益の平均・日数・HACのtを返す"},
#   "引数": {"x": "日の損益(bp)"},
#   "戻り値": {"d": "平均、日数、t(ラグ5)"}
# }
def describe(x) -> dict:
    x = np.asarray(x, float)
    return {
        "mean_bp": round(float(x.mean()), 3),
        "n_days": int(len(x)),
        "t_hac5": round(float(hac_tstat(x, lags=LAGS)["t"]), 2),
    }


# {
#   "責務": {"pair_stats": "2つの建てた日だけの系列から、相関・同時に建てた割合・等分の組の成績を出す"},
#   "処理": ["両方の日の和集合で、建てない日を0とする", "相関と等分平均とHACのtを出す"],
#   "引数": {"a": "ルールAの日の損益", "b": "ルールBの日の損益"},
#   "戻り値": {"res": "辞書"}
# }
def pair_stats(a: pd.Series, b: pd.Series) -> dict:
    u = a.index.union(b.index)
    au, bu = a.reindex(u).fillna(0.0), b.reindex(u).fillna(0.0)
    both = a.index.intersection(b.index)
    pair = (au + bu) / 2
    return {
        "union_days": int(len(u)),
        "both_trade_days": int(len(both)),
        "both_trade_share": round(len(both) / len(u), 4),
        "corr_union_zero_filled": round(corr(au, bu), 4),
        "corr_both_days_only": round(corr(a.loc[both], b.loc[both]), 4) if len(both) > 2 else None,
        "pair_equal_weight": describe(pair),
        "a_on_union": describe(au),
        "b_on_union": describe(bu),
    }


def main() -> None:
    run = _load("catalog_run_main", "scripts/research/catalog_run.py")
    mac = _load("catalog_macro_main", "scripts/research/catalog_macro.py")
    assert run.HOLDOUT == CUTOFF
    o, h, lo, c, cost = run.load_equity_daily()
    assert c.index.max() < CUTOFF
    # 記録と同じ銘柄だけに絞る(費用は記録と同じく銘柄ごと10bp)
    o, h, lo, c = (t[RECORD_SYMBOLS] for t in (o, h, lo, c))
    cost = {k: v for k, v in cost.items() if k in RECORD_SYMBOLS}
    costs = pd.Series(cost)[c.columns]
    a_name, b_name = "equity C3 P_bigbody_fade hold5", "C4 CL=F_rev5 hold5 (equity group)"
    sig = run.signals(o, h, lo, c)["P_bigbody_fade"]
    calendar = pd.date_range(c.index.min(), c.index.max(), freq="D")
    s = mac.macro_signals(mac.load_macro_closes(), calendar, mac.macro_lags())["CL=F_rev5"]
    al = s.reindex(c.index)
    pos4 = pd.DataFrame(
        np.repeat(al.to_numpy()[:, None], c.shape[1], axis=1), index=c.index, columns=c.columns
    )
    a_all = daily_net(sig, o, c, costs, HOLD)
    b_all = daily_net(pos4, o, c, costs, HOLD)
    a, b = a_all.loc["2021-12-01":"2023-06-30"], b_all.loc["2021-12-01":"2023-06-30"]
    res = {
        "cutoff": str(CUTOFF.date()),
        "period": "equity discovery 2021-12-01..2023-06-30",
        "rules": {a_name: describe(a), b_name: describe(b)},
        "pair": pair_stats(a, b),
        "note": "損益はbp/日(銘柄平均/保有日)。建てない日は和集合で0。相関は和集合0埋めと両方建てた日だけの2通り",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    assert not math.isnan(res["pair"]["pair_equal_weight"]["mean_bp"])


if __name__ == "__main__":
    main()
