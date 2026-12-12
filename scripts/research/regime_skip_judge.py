# {
#   "責務": {"regime_skip_judge": "登録済みの判定(config/regime_skip.toml)で、荒れた日(波の指標が発見期間で上位3分の1)を見送ると、C3とC4の勝率と年あたり円の両方が保留期間で良くなるかを一度だけ判定する"},
#   "補足": [
#     "保留期間は2026-08-29以降。発見の期間(2023-06-30まで)で決めた切り口の値だけを使う",
#     "指標は前日までの終値だけで作る(その日と未来は使わない)",
#     "使い方: python -I scripts/research/regime_skip_judge.py",
#     "結果: results/forward/regime_skip_judge.json"
#   ]
# }
import importlib.util
import json
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config" / "regime_skip.toml"
OUT = ROOT / "results" / "forward" / "regime_skip_judge.json"
# 設定の値と一致させる(テストで照合)
HOLDOUT_START = pd.Timestamp("2026-08-29")
DISCOVERY_START = pd.Timestamp("2021-12-01")
DISCOVERY_END = pd.Timestamp("2023-06-30")
HOLD = 5
BLOCK = 5
RUNS = 10000
SEED = 0
CAPITAL = 100000
DAYS_PER_YEAR = 252
ALPHA = 0.05
MIN_TRADE_DAYS = 60
WINDOW = 20
QUANTILE = 2 / 3
INDICATORS = ("SPY", "1321.T")


# {
#   "責務": {"_load": "ファイルの場所からモジュールを読み込む"},
#   "処理": ["指定の場所からモジュールを作って実行する"],
#   "引数": {"name": "モジュール名", "path": "ファイルの場所"},
#   "戻り値": {"mod": "読み込んだモジュール"}
# }
def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# {
#   "責務": {"block_bootstrap_p": "日の差の系列の平均が0以下である確率を、円環ブロックのブートストラップで片側pとして返す"},
#   "処理": ["系列を中心化せず、ブロック開始位置を一様に引いて円環に連結し、平均を作る", "平均が0以下の割合を数える"],
#   "引数": {"d": "日の差の系列", "block": "ブロック長(日)", "runs": "回数", "seed": "乱数の種"},
#   "戻り値": {"p": "ブートストラップ平均が0以下の割合"}
# }
def block_bootstrap_p(d, block: int = BLOCK, runs: int = RUNS, seed: int = SEED) -> float:
    d = np.asarray(d, float)
    n = len(d)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(runs, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
    means = d[idx.reshape(runs, -1)[:, :n]].mean(axis=1)
    return float((means <= 0).mean())


# {
#   "責務": {"summarize": "日の損益(bp、全日に0埋め)から建てた日数・勝率・年あたり円を出す"},
#   "引数": {"net": "全日の損益(建てない日は0)", "traded": "建てた日か(真偽)"},
#   "戻り値": {"res": "建てた日数・勝率・年あたり円"}
# }
def summarize(net: pd.Series, traded: pd.Series) -> dict:
    t = net[traded]
    return {
        "trade_days": int(traded.sum()),
        "win_rate": float((t > 0).mean()) if len(t) else float("nan"),
        "yen_per_year": float(CAPITAL * (net / 1e4).mean() * DAYS_PER_YEAR),
    }


# {
#   "責務": {"vol_indicator": "ある銘柄の、前日までの直近の日次リターン絶対値の平均(波の指標)を日ごとに作る"},
#   "処理": ["その銘柄が取引した日だけで終値の変化率の絶対値と直近WINDOW日の平均を出す", "全日の表に前の値を引き継いで広げる", "全日の表で1日ずらして、その日の値が前日までの終値だけで決まるようにする"],
#   "引数": {"close": "終値の系列(日付順。休場日は欠け)", "window": "平均を取る日数"},
#   "戻り値": {"ind": "その日の指標(前日までの終値だけを使う)"}
# }
def vol_indicator(close: pd.Series, window: int = WINDOW) -> pd.Series:
    own = close.dropna()
    m = own.pct_change().abs().rolling(window, min_periods=window).mean()
    return m.reindex(close.index.union(own.index)).ffill().shift(1).reindex(close.index)


# {
#   "責務": {"discovery_cutoff": "指標の上位3分の1の境目(67%点)を、発見期間の日だけで求める"},
#   "処理": ["発見の期間の範囲に入る日だけを選ぶ", "欠けを除いて分位点を取る"],
#   "引数": {"ind": "指標(日付index)", "start": "発見の開始日", "end": "発見の終了日", "q": "分位(既定は3分の2)"},
#   "戻り値": {"cut": "境目の値"}
# }
def discovery_cutoff(
    ind: pd.Series, start=DISCOVERY_START, end=DISCOVERY_END, q: float = QUANTILE
) -> float:
    d = ind[(ind.index >= start) & (ind.index <= end)].dropna()
    return float(d.quantile(q))


# {
#   "責務": {"rough_days": "指標が境目より大きい日を荒れた日として返す"},
#   "引数": {"ind": "指標", "cut": "境目の値"},
#   "戻り値": {"rough": "荒れた日か(真偽。指標が欠けの日は偽)"}
# }
def rough_days(ind: pd.Series, cut: float) -> pd.Series:
    return (ind > cut).fillna(False)


# {
#   "責務": {"build_series": "C3とC4の日の損益(建てた日だけ)と、指標用の終値表と、決済が確定した日の一覧を作る"},
#   "処理": ["読み込みの上限を広げて価格を読む", "5銘柄に絞りC3とC4の位置を作る", "日の損益を作る"],
#   "引数": [],
#   "戻り値": {"a_all": "C3の日の損益", "b_all": "C4の日の損益", "c": "終値表", "ok": "決済が確定した日か(真偽の系列)"}
# }
def build_series():
    pc = _load("pair_compat", ROOT / "scripts" / "research" / "pair_compat.py")
    run = _load("catalog_run_main", pc.MAIN_ROOT / "scripts" / "research" / "catalog_run.py")
    mac = _load("catalog_macro_main", pc.MAIN_ROOT / "scripts" / "research" / "catalog_macro.py")
    far = pd.Timestamp("2100-01-01")
    run.HOLDOUT = far
    mac.catalog_run.HOLDOUT = far
    o, h, lo, c, cost = run.load_equity_daily()
    syms = list(pc.RECORD_SYMBOLS)
    o, h, lo, c = (t[syms] for t in (o, h, lo, c))
    costs = pd.Series({s: 10.0 for s in syms})[c.columns]
    sig = run.signals(o, h, lo, c)["P_bigbody_fade"]
    calendar = pd.date_range(c.index.min(), c.index.max(), freq="D")
    s = mac.macro_signals(mac.load_macro_closes(), calendar, mac.macro_lags())["CL=F_rev5"]
    al = s.reindex(c.index)
    pos4 = pd.DataFrame(
        np.repeat(al.to_numpy()[:, None], c.shape[1], axis=1), index=c.index, columns=c.columns
    )
    a_all = pc.daily_net(sig, o, c, costs, HOLD)
    b_all = pc.daily_net(pos4, o, c, costs, HOLD)
    ok = np.log(c.shift(-(HOLD - 1)) / o).notna().any(axis=1)
    return a_all, b_all, c, ok


# {
#   "責務": {"skip_variant": "荒れた日を見送った損益と建てた日の真偽を、全日(確定した日)に0埋めして返す"},
#   "処理": ["全日に揃えて欠けを0にする", "荒れた日は損益を0・建てていない扱いにする"],
#   "引数": {"all_net": "建てた日だけの損益", "days": "対象の全日", "rough": "荒れた日か(None なら見送りなし)"},
#   "戻り値": {"net": "全日の損益", "traded": "建てた日か"}
# }
def skip_variant(all_net: pd.Series, days: pd.DatetimeIndex, rough: pd.Series | None):
    net = all_net.reindex(days).fillna(0.0)
    traded = pd.Series(days.isin(all_net.index), index=days)
    if rough is not None:
        r = rough.reindex(days).fillna(False).astype(bool)
        net = net.where(~r, 0.0)
        traded = traded & ~r
    return net, traded


# {
#   "責務": {"main": "設定を読み、保留期間のC3・C4と見送り版を作って判定し、JSONに書く"},
#   "処理": ["設定と定数の一致を確かめる", "価格を読み指標と境目(設定の値)で荒れた日を決める", "保留期間の成績とブートストラップpを出して判定する"],
#   "引数": [],
#   "戻り値": []
# }
def main() -> None:
    cfg = tomllib.loads(CONFIG.read_text(encoding="utf-8"))["judge"]
    assert pd.Timestamp(cfg["holdout_start"]) == HOLDOUT_START
    assert pd.Timestamp(cfg["discovery_end"]) == DISCOVERY_END
    assert cfg["hold_days"] == HOLD and cfg["bootstrap_block_days"] == BLOCK
    assert cfg["bootstrap_runs"] == RUNS and cfg["bootstrap_seed"] == SEED
    assert cfg["alpha_one_sided"] == ALPHA and cfg["capital_yen"] == CAPITAL
    assert cfg["trading_days_per_year"] == DAYS_PER_YEAR
    assert cfg["min_holdout_trade_days"] == MIN_TRADE_DAYS and cfg["trials"] == len(INDICATORS)
    assert cfg["indicator_window_days"] == WINDOW and cfg["indicator_symbol"] in INDICATORS
    a_all, b_all, c, ok = build_series()
    ind = vol_indicator(c[cfg["indicator_symbol"]], WINDOW)
    cut = float(cfg["cutoff_value"])
    # 設定の境目が発見期間だけから再現できることを確かめる
    assert abs(discovery_cutoff(ind) - cut) < 1e-9
    rough = rough_days(ind, cut)
    days = ok.index[ok & (ok.index >= HOLDOUT_START)]
    assert days.min() >= HOLDOUT_START > DISCOVERY_END
    out = {}
    for name, allnet in (("C3", a_all), ("C4", b_all)):
        net0, tr0 = skip_variant(allnet, days, None)
        net1, tr1 = skip_variant(allnet, days, rough)
        out[name] = {"base": summarize(net0, tr0), "skip": summarize(net1, tr1)}
        out[name]["p_skip_minus_base"] = block_bootstrap_p((net1 - net0).to_numpy() * CAPITAL / 1e4)
    res = {
        "holdout_start": str(HOLDOUT_START.date()),
        "last_price_date": str(c.index.max().date()),
        "last_day_used": str(days.max().date()) if len(days) else None,
        "n_days": int(len(days)),
        "indicator": cfg["indicator_symbol"],
        "cutoff_value": cut,
        "rough_days_in_holdout": int(rough.reindex(days).fillna(False).sum()),
        **out,
    }
    beats = all(
        out[r]["skip"][k] > out[r]["base"][k]
        for r in ("C3", "C4")
        for k in ("win_rate", "yen_per_year")
    )
    sig_ok = all(out[r]["p_skip_minus_base"] < ALPHA for r in ("C3", "C4"))
    enough = all(out[r]["skip"]["trade_days"] >= MIN_TRADE_DAYS for r in ("C3", "C4"))
    if not enough:
        res["decision"] = "inconclusive"
    else:
        res["decision"] = "adopt" if beats and sig_ok else "not adopt"
    res["beats_all_four"] = bool(beats)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
