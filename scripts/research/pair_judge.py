# {
#   "責務": {"pair_judge": "登録済みの判定(config/pair_c3_c4.toml)で、C3とC4の等分の組が保留期間でC3単独・C4単独に勝つかを一度だけ判定する"},
#   "補足": [
#     "保留期間は2026-08-29以降。発見の期間(2023-06-30まで)は判定に使わない",
#     "信号の立ち上げには保留開始前の過去の価格を使う(未来は使わない)",
#     "使い方: python -I scripts/research/pair_judge.py",
#     "結果: results/forward/pair_c3_c4_judge.json"
#   ]
# }
import importlib.util
import json
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config" / "pair_c3_c4.toml"
OUT = ROOT / "results" / "forward" / "pair_c3_c4_judge.json"
# 設定の値と一致させる(テストで照合)
HOLDOUT_START = pd.Timestamp("2026-08-29")
DISCOVERY_END = pd.Timestamp("2023-06-30")
HOLD = 5
BLOCK = 5
RUNS = 10000
SEED = 0
CAPITAL = 100000
DAYS_PER_YEAR = 252
ALPHA = 0.05
MIN_TRADE_DAYS = 60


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
#   "責務": {"summarize": "日の損益(bp、保留の全日に0埋め)から勝率と年あたり円を出す"},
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
#   "責務": {"main": "設定を読み、保留期間のC3・C4・組を作って判定し、JSONに書く"},
#   "処理": ["設定と定数の一致を確かめる", "保留の日まで読む上限を広げて価格を読む", "C3とC4の日の損益を作る", "指標とブートストラップpを出して判定する"],
#   "引数": [],
#   "戻り値": []
# }
def main() -> None:
    cfg = tomllib.loads(CONFIG.read_text(encoding="utf-8"))["judge"]
    assert pd.Timestamp(cfg["holdout_start"]) == HOLDOUT_START
    assert (cfg["hold_days"], cfg["bootstrap_block_days"], cfg["bootstrap_runs"]) == (
        HOLD,
        BLOCK,
        RUNS,
    )
    assert cfg["bootstrap_seed"] == SEED and cfg["alpha_one_sided"] == ALPHA
    assert cfg["capital_yen"] == CAPITAL and cfg["trading_days_per_year"] == DAYS_PER_YEAR
    assert cfg["min_holdout_trade_days"] == MIN_TRADE_DAYS and cfg["trials"] == 1
    pc = _load("pair_compat", ROOT / "scripts" / "research" / "pair_compat.py")
    run = _load("catalog_run_main", pc.MAIN_ROOT / "scripts" / "research" / "catalog_run.py")
    mac = _load("catalog_macro_main", pc.MAIN_ROOT / "scripts" / "research" / "catalog_macro.py")
    # 読み込みの上限(HOLDOUT)を広げて保留の日も読む。最後に保留の開始日以降だけを使う
    far = pd.Timestamp("2100-01-01")
    run.HOLDOUT = far
    mac.catalog_run.HOLDOUT = far
    o, h, lo, c, cost = run.load_equity_daily()
    syms = list(cfg["symbols"])
    assert syms == pc.RECORD_SYMBOLS
    o, h, lo, c = (t[syms] for t in (o, h, lo, c))
    costs = pd.Series({s: cfg["cost_bp_per_symbol"] for s in syms})[c.columns]
    sig = run.signals(o, h, lo, c)["P_bigbody_fade"]
    calendar = pd.date_range(c.index.min(), c.index.max(), freq="D")
    s = mac.macro_signals(mac.load_macro_closes(), calendar, mac.macro_lags())["CL=F_rev5"]
    al = s.reindex(c.index)
    pos4 = pd.DataFrame(
        np.repeat(al.to_numpy()[:, None], c.shape[1], axis=1), index=c.index, columns=c.columns
    )
    a_all = pc.daily_net(sig, o, c, costs, HOLD)
    b_all = pc.daily_net(pos4, o, c, costs, HOLD)
    # 決済が確定した日だけが全日(最後の保留日-1日は決済が未確定)
    ret_ok = np.log(c.shift(-(HOLD - 1)) / o).notna().any(axis=1)
    days = ret_ok.index[ret_ok & (ret_ok.index >= HOLDOUT_START)]
    a_h = a_all[a_all.index >= HOLDOUT_START]
    b_h = b_all[b_all.index >= HOLDOUT_START]
    # 発見の期間は判定に使わない
    assert days.min() >= HOLDOUT_START > DISCOVERY_END
    assert a_h.index.min() >= HOLDOUT_START and b_h.index.min() >= HOLDOUT_START
    a = a_h.reindex(days).fillna(0.0)
    b = b_h.reindex(days).fillna(0.0)
    ta = pd.Series(days.isin(a_h.index), index=days)
    tb = pd.Series(days.isin(b_h.index), index=days)
    pair = (a + b) / 2
    tp = ta | tb
    res = {
        "holdout_start": str(HOLDOUT_START.date()),
        "last_price_date": str(c.index.max().date()),
        "last_day_used": str(days.max().date()) if len(days) else None,
        "n_days": int(len(days)),
        "C3": summarize(a, ta),
        "C4": summarize(b, tb),
        "pair": summarize(pair, tp),
    }
    res["p_pair_minus_C4"] = block_bootstrap_p((pair - b).to_numpy() * CAPITAL / 1e4)
    res["p_pair_minus_C3"] = block_bootstrap_p((pair - a).to_numpy() * CAPITAL / 1e4)
    beats = all(
        res["pair"][k] > res[r][k] for r in ("C3", "C4") for k in ("win_rate", "yen_per_year")
    )
    sig_ok = res["p_pair_minus_C4"] < ALPHA and res["p_pair_minus_C3"] < ALPHA
    if res["pair"]["trade_days"] < MIN_TRADE_DAYS:
        res["decision"] = "inconclusive"
    else:
        res["decision"] = "adopt" if beats and sig_ok else "not adopt"
    res["beats_all_four"] = bool(beats)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
