"""3規則を元手10万円の円で測る(年あたりの円・最悪日・最大の落ち込み・破産確率)。

入力: disc3_by_symbol.py と同じ2つの取引表(遅れ5分、費用後のbp)。--before で期間を絞れる。
建玉: 1取引の建玉(円)は固定。同時に開いている取引の数の99%点で、建玉の合計が元手のレバレッジ上限
  (既定2倍)に収まるように決める。保有は規則ごとに固定(spike60・bounce60は60分、crowd240は240分)。
破産確率: 日の損益の定常ブートストラップ(平均ブロック10日)で365日の道を作り、元手の半分以下・0以下になる割合。
注意: 局面で絞る案は、同じデータで見つけた局面なので楽観的(事前固定ではない)。
出力: 標準出力と results/discovery/disc3_yen.json。
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HOLD_MIN = {"disc_spike60": 60, "disc_bounce60": 60, "disc_crowd240": 240}
CAPITAL = 100_000.0


# {
#   "責務": {"p99_concurrent": "同時に開いている取引の数の、時間で重みをつけた99%点と最大を返す"},
#   "処理": ["開始と終了のイベントを時刻順に並べる", "区間ごとの同時数と長さから99%点を求める"],
#   "引数": {"ts": "開始時刻(ms)", "hold_ms": "保有(ms)"},
#   "戻り値": {"result": "(99%点, 最大)"}
# }
def p99_concurrent(ts: np.ndarray, hold_ms: np.ndarray) -> tuple[int, int]:
    ev = np.concatenate([ts, ts + hold_ms])
    dv = np.concatenate([np.ones(len(ts)), -np.ones(len(ts))])
    order = np.argsort(ev, kind="stable")
    ev, dv = ev[order], dv[order]
    cur = np.cumsum(dv)
    dur = np.diff(ev)
    lv = cur[:-1]
    srt = np.argsort(lv)
    cw = np.cumsum(dur[srt])
    p99 = int(lv[srt][np.searchsorted(cw, 0.99 * cw[-1])])
    return max(p99, 1), int(cur.max())


# {
#   "責務": {"stationary_paths": "日の損益から定常ブートストラップで365日の道を作り、累積損益の道を返す"},
#   "引数": {"x": "日の損益(円)", "n_paths": "道の数", "mean_block": "平均ブロック長", "seed": "乱数の種"},
#   "戻り値": {"result": "形(n_paths, 365)の累積損益"}
# }
def stationary_paths(x: np.ndarray, n_paths: int, mean_block: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(x)
    out = np.empty((n_paths, 365))
    for i in range(n_paths):
        idx = np.empty(365, dtype=int)
        j, cur = 0, int(rng.integers(n))
        while j < 365:
            idx[j] = cur
            j += 1
            cur = int(rng.integers(n)) if rng.random() < 1 / mean_block else (cur + 1) % n
        out[i] = np.cumsum(x[idx])
    return out


# {
#   "責務": {"evaluate": "取引の集まりを円の日損益にして、年あたりの円・最悪日・落ち込み・破産確率を返す"},
#   "処理": ["同時数から1取引の建玉を決める", "日の損益(円)を全日で0埋め", "ブートストラップの道で破産確率を測る"],
#   "引数": {"t": "取引表", "days": "全日の配列", "lev": "レバレッジ上限"},
#   "戻り値": {"result": "指標の辞書"}
# }
def evaluate(t: pd.DataFrame, days: np.ndarray, lev: float, strict: bool = False) -> dict:
    if t.empty:
        return {"n": 0}
    hold = t["rule"].map(HOLD_MIN).to_numpy() * 60_000
    p99, mx = p99_concurrent(t["ts"].to_numpy(), hold)
    # 既定は99%の時間で上限内。strictは最大同時数でも上限内(建玉は固定で、資本に応じて変えない)
    notional = lev * CAPITAL / (mx if strict else p99)
    pnl = t["net"].to_numpy() / 1e4 * notional
    daily = pd.Series(pnl).groupby(t["day"].to_numpy()).sum().reindex(days, fill_value=0.0)
    x = daily.to_numpy()
    eq = CAPITAL + np.cumsum(x)
    dd = float(np.max(np.maximum.accumulate(eq) - eq))
    paths = stationary_paths(x, 2000, 10, seed=7)
    year = paths[:, -1]
    path_min = (CAPITAL + paths).min(axis=1)
    return {
        "n": len(t),
        "建玉の決め方": "最大同時数で上限内" if strict else "同時数99%点で上限内",
        "観測日数": len(days),
        "取引のある日数": int(t["day"].nunique()),
        "1取引の建玉円": round(notional),
        "同時数99%点": p99,
        "同時数最大": mx,
        "最大時の建玉倍率": round(mx * notional / CAPITAL, 2),
        "日平均円": float(x.mean()),
        "年換算円(日平均×365)": float(x.mean() * 365),
        "最悪日円": float(x.min()),
        "最大の落ち込み円": dd,
        "1年の損益5%点円": float(np.percentile(year, 5)),
        "元手半分以下の確率": float((path_min <= CAPITAL / 2).mean()),
        "元手ゼロ以下の確率": float((path_min <= 0).mean()),
    }


# {
#   "責務": {"main": "全取引と、局面で絞った案を円で評価して表示・保存する"},
#   "引数": [],
#   "戻り値": []
# }
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--disc", type=Path, default=Path("results/discovery/disc3_trades_all.csv"))
    ap.add_argument(
        "--oos", type=Path, default=Path("E:/program_files/soft/claude/tmp/disc3_oos_trades.csv")
    )
    ap.add_argument("--delay", default="5分")
    ap.add_argument("--before", default="2026-11-01", help="この日(UTC)より前の取引だけ使う")
    ap.add_argument("--lev", type=float, default=2.0)
    ap.add_argument("--out", type=Path, default=Path("results/discovery/disc3_yen.json"))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cut = pd.Timestamp(args.before, tz="UTC").value // 10**6
    t = pd.concat([pd.read_csv(args.disc), pd.read_csv(args.oos)], ignore_index=True)
    t = t[(t["delay"] == args.delay) & (t["ts"] < cut)].copy()
    days = np.arange(t["day"].min(), t["day"].max() + 1)
    gate = (
        ((t["rule"] == "disc_spike60") & (t["荒さ"] == "荒れ"))
        | ((t["rule"] == "disc_crowd240") & (t["JST時間帯"].astype(str) == "12"))
        | (t["rule"] == "disc_bounce60")
    )
    cases = {
        "全取引(絞らない)": t,
        "局面で絞る(楽観的)": t[gate],
        "bounce60だけ": t[t["rule"] == "disc_bounce60"],
        "spike60の荒れだけ": t[(t["rule"] == "disc_spike60") & (t["荒さ"] == "荒れ")],
    }
    res = {}
    print(f"期間 {len(days)}日、元手{CAPITAL:,.0f}円、レバレッジ上限{args.lev}倍、遅れ{args.delay}")
    for name, g in cases.items():
        for strict in (False, True):
            r = evaluate(g, days, args.lev, strict)
            res[f"{name}|{r.get('建玉の決め方')}"] = r
            print(f"\n== {name} ({r.get('建玉の決め方')})")
            for k, v in r.items():
                print(f"   {k}: {v:,.4g}" if isinstance(v, float) else f"   {k}: {v}")
    args.out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
