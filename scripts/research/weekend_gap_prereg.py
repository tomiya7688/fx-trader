"""週末ギャップの再測定(事前の固定どおり)。決まりは docs/verification/20261212-weekend-gap-preregistration.md。"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np

import commodity_lib as L
from fx_trader.analysis.inference_overfit import hac_tstat, stationary_bootstrap_ci
from fx_trader.strategies.weekend_gap import GapSettings, WeekendGapDecider

GAP_MIN = 360  # 休場とみなすFX1分足の間隔(分)
HOLD_MIN = 60  # 保有の長さ(分)
SPREAD_BARS = 5  # 費用に使う再開後の分数
STALE_MIN = 5  # 直前値として許す古さ(分)
START_MIN = 1618434000000 // 60000  # 2021-04-14
END_MIN = 1795211820000 // 60000  # 2026-11-20
BTC_RT_SENS_BP = 2.3  # BTC費用の感度の行(bp)
YEN_BASE = 100000  # 元手(円)、倍率1倍
OUT = (
    Path(__file__).resolve().parents[2]
    / "results"
    / "research"
    / "weekend_gap_prereg_20261212.json"
)


# {
#   "責務": {"spread_map": "AUD/JPYの分ごとのスプレッド(bp)を読み取り専用で返す"},
#   "処理": ["DBをmode=roで開く(記録中のためimmutableは使わない)", "bid/askの両方がある分だけ、終値の差を中値で割ってbpにする"],
#   "引数": {"fx_t": "FX中値の分の配列", "fx_mid": "FX中値の配列"},
#   "戻り値": {"map": "分 -> スプレッド(bp) の辞書"}
# }
def spread_map(fx_t: np.ndarray, fx_mid: np.ndarray) -> dict[int, float]:
    c = sqlite3.connect(f"file:{L.DB}?mode=ro", uri=True)
    try:
        rows = c.execute(
            "select start_ms, max(cast(close as real))-min(cast(close as real)) from bars"
            " where source='fxcm' and symbol='AUD_JPY' and timeframe='1m' and price_type in ('bid','ask')"
            " group by start_ms having count(*)=2"
        ).fetchall()
    finally:
        c.close()
    mid = dict(zip(fx_t.tolist(), fx_mid.tolist()))
    out: dict[int, float] = {}
    for ms, sp in rows:
        m = int(ms) // 60000
        if m in mid and mid[m] > 0:
            out[m] = float(sp) / mid[m] * 1e4
    return out


# {
#   "責務": {"last_at": "指定分以前の最後の値を、古さの上限つきで返す"},
#   "引数": {"t": "昇順の分の配列", "v": "値の配列", "m": "分", "stale": "許す古さ(分)"},
#   "戻り値": {"value": "値。無い・古すぎるときは None"}
# }
def last_at(t: np.ndarray, v: np.ndarray, m: int, stale: int):
    i = int(np.searchsorted(t, m, side="right")) - 1
    if i < 0 or m - int(t[i]) > stale:
        return None
    return float(v[i])


# {
#   "責務": {"exact_at": "指定分ちょうどの値を返す"},
#   "引数": {"t": "昇順の分の配列", "v": "値の配列", "m": "分"},
#   "戻り値": {"value": "値。無いときは None"}
# }
def exact_at(t: np.ndarray, v: np.ndarray, m: int):
    i = int(np.searchsorted(t, m))
    if i < len(t) and int(t[i]) == m:
        return float(v[i])
    return None


# {
#   "責務": {"build_rows": "休場ごとにX・ギャップ・保有損益を作り、固定の決まりで判断して取引の行を返す"},
#   "処理": ["FX間隔が360分超の区間を休場とする", "期間内の休場だけ、欠けがなければ値を作る", "判断器は欠けた休場も含め学習を更新する(欠けは除く)", "見送りでなければ費用後の損益を記録する"],
#   "引数": {},
#   "戻り値": {"rows": "取引の辞書のリスト"}
# }
def build_rows() -> list[dict]:
    fx_t, fx_mid = L.db_1m("fxcm", "AUD_JPY")
    btc_t, btc = L.db_1m("gmo_crypto", "BTC_JPY")
    sp = spread_map(fx_t, fx_mid)
    decider = WeekendGapDecider(GapSettings(min_n=30, thr_bp=10.0, cost_bp=0.0, clip_bp=0.0))
    rows: list[dict] = []
    gaps = np.where(np.diff(fx_t) > GAP_MIN)[0]
    for i in gaps.tolist():
        start, reopen = int(fx_t[i]), int(fx_t[i + 1])
        if not (START_MIN <= start <= END_MIN):
            continue
        x_end = last_at(btc_t, btc, reopen, STALE_MIN)
        x_start = last_at(btc_t, btc, start, STALE_MIN)
        fx_start = last_at(fx_t, fx_mid, start, STALE_MIN)
        fx_open = exact_at(fx_t, fx_mid, reopen)
        post_px = exact_at(fx_t, fx_mid, reopen + HOLD_MIN)
        if None in (x_end, x_start, fx_start, fx_open, post_px):
            continue
        sps = [sp.get(reopen + k) for k in range(SPREAD_BARS)]
        if any(s is None for s in sps):
            continue
        x_bp = (np.log(x_end) - np.log(x_start)) * 1e4
        gap_bp = (np.log(fx_open) - np.log(fx_start)) * 1e4
        post_bp = (np.log(post_px) - np.log(fx_open)) * 1e4
        cost_bp = float(np.mean(sps))
        d = decider.decide(float(x_bp), float(gap_bp))
        decider.settle(float(x_bp), float(gap_bp), d, float(post_bp))
        if d.side == 0:
            continue
        rows.append(
            {
                "start_min": start,
                "reopen_min": reopen,
                "x_bp": float(x_bp),
                "gap_bp": float(gap_bp),
                "post_bp": float(post_bp),
                "side": int(d.side),
                "cost_bp": cost_bp,
                "net_bp": float(d.side * post_bp - cost_bp),
            }
        )
    return rows


# {
#   "責務": {"judge": "固定の4条件で合否を判定し、報告用の値を返す"},
#   "処理": ["取引数50未満は判定できず", "平均・ブロック1のブートストラップ区間・HAC検定・前後半の平均を出す", "4条件を全部満たせば合格", "年あたりの円とBTC費用の感度を出す"],
#   "引数": {"rows": "build_rows の戻り値"},
#   "戻り値": {"summary": "判定と指標の辞書"}
# }
def judge(rows: list[dict]) -> dict:
    n = len(rows)
    if n < 50:
        return {"verdict": "判定できず", "n": n}
    net = np.array([r["net_bp"] for r in rows], dtype=float)
    mean = float(net.mean())
    boot = stationary_bootstrap_ci(net, mean_block=1.0, b=2000, seed=0)
    h = hac_tstat(net)
    half = n // 2
    first, second = float(net[:half].mean()), float(net[half:].mean())
    conditions = {
        "mean_gt_0": mean > 0,
        "ci_lower_gt_0": boot["ci"][0] > 0,
        "first_half_gt_0": first > 0,
        "second_half_gt_0": second > 0,
        "p_lt_0.05": h["p"] < 0.05,
    }
    years = (rows[-1]["reopen_min"] - rows[0]["reopen_min"]) / (60 * 24 * 365.25)
    return {
        "verdict": "合格" if all(conditions.values()) else "不合格",
        "n": n,
        "mean_net_bp": mean,
        "mean_gross_bp": float(np.mean([r["side"] * r["post_bp"] for r in rows])),
        "mean_cost_bp": float(np.mean([r["cost_bp"] for r in rows])),
        "ci95_mean_net_bp": list(boot["ci"]),
        "t": h["t"],
        "p": h["p"],
        "first_half_mean_bp": first,
        "second_half_mean_bp": second,
        "worst_net_bp": float(net.min()),
        "years": years,
        "annual_yen": float(net.sum() / 1e4 * YEN_BASE / years),
        "mean_net_bp_with_btc_cost": float((net - BTC_RT_SENS_BP).mean()),
        "conditions": conditions,
    }


# {
#   "責務": {"main": "測定を実行し、結果JSONを書き、要約を表示する"},
#   "処理": ["取引の行を作る", "判定する", "results/research にJSONを書く", "要約を表示する"],
#   "引数": {},
#   "戻り値": []
# }
def main() -> None:
    rows = build_rows()
    summary = judge(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps({"summary": summary, "trades": rows}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
