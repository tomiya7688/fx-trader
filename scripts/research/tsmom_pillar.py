# {
#   "責務": {"tsmom_pillar": "時系列モメンタム(過去252日の対数リターンの符号で売買)の柱を、発見の期間(2021-12-01〜2023-06-30)だけで測り、事前に固定した3条件で判定する"},
#   "補足": [
#     "仕様は docs/verification/20261213-tsmom-pillar-preregistration.md。窓(252日)・保有(5日)・費用(往復10bp)は固定し、結果を見て変えない",
#     "保留期間(2026-08-29以降)の行は結果に使わない。読み込みは既存の build_series と load_equity_daily の動きに従う",
#     "使い方: .venv/Scripts/python.exe -I scripts/research/tsmom_pillar.py",
#     "結果: results/discovery/tsmom_pillar.json"
#   ]
# }
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.costs.canonical import STUDY_ROUNDTRIP_BP

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "discovery" / "tsmom_pillar.json"
# 仕様で固定した値(変えない)
LOOKBACK = 252
HOLD = 5
COST_BP = STUDY_ROUNDTRIP_BP
DISC_START = pd.Timestamp("2021-12-01")
DISC_END = pd.Timestamp("2023-06-30")
HOLDOUT_START = pd.Timestamp("2026-08-29")
LAGS = 5
MIN_T = 2.0
MAX_ABS_CORR = 0.3


# {
#   "責務": {"_load": "指定の場所から既存の測定モジュールを読み込む(テストと同じ方法)"},
#   "処理": ["ファイルの場所からモジュールを作って実行する"],
#   "引数": {"name": "モジュール名", "path": "ファイルの場所"},
#   "戻り値": {"mod": "読み込んだモジュール"}
# }
def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PC = _load("pair_compat", ROOT / "scripts" / "research" / "pair_compat.py")
RS = _load("regime_skip_judge", ROOT / "scripts" / "research" / "regime_skip_judge.py")


# {
#   "責務": {"signal_sign": "各日の終値から過去252日の対数リターンの符号(+1/-1/0)を作る。その日の終値までを使い、未来は使わない"},
#   "処理": ["log(c / c の252日前) を計算する", "符号にする", "欠けは0(建てない)にする"],
#   "引数": {"c": "日×銘柄の終値", "lookback": "信号の窓(取引日)"},
#   "戻り値": {"sig": "日×銘柄の符号(shiftしない。daily_net が1日遅らせて建てる)"}
# }
def signal_sign(c: pd.DataFrame, lookback: int = LOOKBACK) -> pd.DataFrame:
    r = np.log(c / c.shift(lookback))
    return np.sign(r).fillna(0.0)


# {
#   "責務": {"discovery_only": "系列を発見期間(2021-12-01〜2023-06-30)の行だけに絞る"},
#   "処理": ["日付の範囲で切る"],
#   "引数": {"s": "日付を索引とする系列またはデータフレーム"},
#   "戻り値": {"d": "発見期間の行だけ"}
# }
def discovery_only(s):
    return s.loc[DISC_START:DISC_END]


# {
#   "責務": {"measure": "時系列モメンタムの費用後の日損益を作り、発見期間の指標(平均・件数・HAC t・C3/C4との相関)を返す"},
#   "処理": ["符号の表を作る", "daily_net で費用後の日損益を作る(建て日だけ)", "発見期間に絞る", "C3・C4との相関を2通り(両方ある日、全日0埋め)で測る"],
#   "引数": {"o": "始値表", "c": "終値表", "a_all": "C3の建て日の日損益", "b_all": "C4の建て日の日損益"},
#   "戻り値": {"res": "指標の辞書(平均・件数・t・相関)"}
# }
def measure(o: pd.DataFrame, c: pd.DataFrame, a_all: pd.Series, b_all: pd.Series) -> dict:
    costs = pd.Series(COST_BP, index=c.columns)
    pos = signal_sign(c)
    net_all = PC.daily_net(pos, o, c, costs, HOLD)
    net = discovery_only(net_all)
    a = discovery_only(a_all)
    b = discovery_only(b_all)
    days = discovery_only(c).index
    stat = PC.describe(net.to_numpy())
    res = {"平均_bp_per_day": stat["mean_bp"], "件数": stat["n_days"], "HAC_t": stat["t_hac5"]}
    for name, other in (("C3", a), ("C4", b)):
        both = net.index.intersection(other.index)
        res[f"相関_{name}_両方建て日"] = _r(
            PC.corr(net.loc[both], other.loc[both]) if len(both) > 2 else float("nan")
        )
        full_x = net.reindex(days).fillna(0.0)
        full_y = other.reindex(days).fillna(0.0)
        res[f"相関_{name}_全日0埋め"] = _r(PC.corr(full_x, full_y))
        res[f"建て日数_{name}同日"] = int(len(both))
    return res


# {
#   "責務": {"_r": "相関などの数値を小数5桁に丸め、NaNはNoneにしてJSONに書けるようにする"},
#   "処理": ["NaNならNoneを返す", "有限値なら5桁に丸める"],
#   "引数": {"x": "数値"},
#   "戻り値": {"v": "丸めた数値かNone"}
# }
def _r(x):
    if x is None or not np.isfinite(x):
        return None
    return round(float(x), 5)


# {
#   "責務": {"judge": "仕様の3条件(平均>0、HAC t>=2、C3・C4との相関の絶対値が両方とも0.3未満)を機械的に判定する"},
#   "処理": ["3条件をそれぞれ判定する", "相関は2通りの定義の両方で0.3未満を要求する(厳しい側)", "全て満たす時だけ採用候補にする"],
#   "引数": {"res": "measure の結果"},
#   "戻り値": {"j": "各条件の真偽と採用候補の真偽"}
# }
def judge(res: dict) -> dict:
    corrs = [res[k] for k in res if k.startswith("相関_") and res[k] is not None]
    cond_mean = res["平均_bp_per_day"] > 0
    cond_t = res["HAC_t"] >= MIN_T
    cond_corr = len(corrs) == 4 and all(abs(v) < MAX_ABS_CORR for v in corrs)
    return {
        "平均が正": bool(cond_mean),
        "HAC_t_ge_2": bool(cond_t),
        "C3_C4相関_絶対値_lt_0.3": bool(cond_corr),
        "採用候補": bool(cond_mean and cond_t and cond_corr),
    }


# {
#   "責務": {"main": "既存の読み込みで株5銘柄の終値・始値とC3・C4を作り、時系列モメンタムの指標を測って判定し、JSONに書く"},
#   "処理": ["既存の load_equity_daily で5銘柄の価格を読む(保留期間は結果に使わない)", "C3・C4を build_series から得る", "measure と judge を実行する", "JSONを書く"],
#   "引数": [],
#   "戻り値": []
# }
def main() -> None:
    run = PC._load("catalog_run_main", PC.MAIN_ROOT / "scripts" / "research" / "catalog_run.py")
    run.HOLDOUT = pd.Timestamp(
        "2100-01-01"
    )  # 既存の build_series と同じ読み込み(結果は発見期間で切る)
    o, h, lo, c, _cost = run.load_equity_daily()
    syms = list(PC.RECORD_SYMBOLS)
    o, c = o[syms], c[syms]
    a_all, b_all, _c4, _ok = RS.build_series()
    res = measure(o, c, a_all, b_all)
    j = judge(res)
    out = {
        "仕様": "docs/verification/20261213-tsmom-pillar-preregistration.md",
        "期間": [str(DISC_START.date()), str(DISC_END.date())],
        "銘柄": syms,
        "窓_日": LOOKBACK,
        "保有_日": HOLD,
        "費用_往復bp": COST_BP,
        "指標": res,
        "判定": j,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
