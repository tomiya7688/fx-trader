"""生成の処理がない流れ ml:eqidx_gbm_wf を逆に読み、執行の仮定と上乗せを測ります(事後の分析)。

銘柄の仮定は、S&P500、Nasdaq総合、日経平均の指数と、金と原油の先物の日足(yahoo)です。
2026-08-29以後の行は使いません。設計は docs/features/stream-reverse.md。
"""

import argparse
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.analysis.inference_overfit import hac_tstat
from fx_trader.integration.stream_reverse import decode_with_holidays

SYMBOLS = ("^GSPC", "^IXIC", "^N225", "GC=F", "CL=F")
STREAM = "ml:eqidx_gbm_wf"
CUT = 20693  # 2026-08-28
START = 19600  # 2023-08-31
YEN_PER_BP = 10.0  # 固定の建玉10万円
FLIP_BP = 2.0
MIN_SHIFT = 20


# {
#   "責務": {"load_prices": "銘柄ごとの日足の始値と終値を、現地の日付の通し番号で読む"},
#   "引数": {"db": "yahoo の日足のデータベース"},
#   "戻り値": {"prices": "銘柄→(列o,cの表)"}
# }
def load_prices(db: Path) -> dict:
    con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    out = {}
    for s in SYMBOLS:
        rows = con.execute(
            "select start_ms, cast(open as real), cast(close as real) from bars "
            "where source='yahoo_1d' and symbol=? order by start_ms",
            (s,),
        ).fetchall()
        a = pd.DataFrame(rows, columns=["t", "o", "c"])
        # 日本の日足は前日15時(UTC)で始まるので、9時間足して現地の日付にする
        a["d"] = (a.t + 9 * 3_600_000) // 86_400_000
        out[s] = (
            a.drop_duplicates("d", keep="last").set_index("d")[["o", "c"]].where(lambda x: x > 0)
        )
    con.close()
    return out


# {
#   "責務": {"moves": "値動きの定義ごとの、日×銘柄の対数の値動き(bp)を作る"},
#   "処理": ["cc は前の終値から当日の終値", "next_open は当日の始値から次の営業日の始値",
#     "lag は前の営業日の cc"],
#   "引数": {"prices": "load_prices の戻り値", "days": "流れの日"},
#   "戻り値": {"moves": "定義→日×銘柄の配列"}
# }
def moves(prices: dict, days) -> dict:
    out = {"cc": {}, "next_open": {}, "gap": {}}
    for s, p in prices.items():
        lc, lo = np.log(p.c), np.log(p.o)
        out["cc"][s] = lc.diff() * 1e4
        out["next_open"][s] = (lo.shift(-1) - lo) * 1e4
        out["gap"][s] = (lo - lc.shift()) * 1e4
    return {k: pd.DataFrame(v).reindex(days)[list(SYMBOLS)].to_numpy() for k, v in out.items()}


# {
#   "責務": {"net": "向きと値動きから、乗り換えの費用を引いた等配分の日の損益(bp)を作る"},
#   "引数": {"pos": "日×銘柄の向き", "r": "日×銘柄の値動き(bp)。休みはnan"},
#   "戻り値": {"pnl": "日の損益(bp)"}
# }
def net(pos, r):
    flips = np.r_[0, (np.diff(pos, axis=0) != 0).sum(axis=1)]
    count = np.isfinite(r).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (np.nansum(pos * r, axis=1) - flips * FLIP_BP) / count


# {
#   "責務": {"summary": "固定の建玉10万円の円、年ごとの円、最大の下げ、HACのt値を返す"},
#   "引数": {"pnl": "日の損益(bp)", "days": "日"},
#   "戻り値": {"row": "要約の辞書"}
# }
def summary(pnl, days) -> dict:
    keep = np.isfinite(pnl)
    yen = pnl[keep] * YEN_PER_BP
    total = np.cumsum(yen)
    years = pd.to_datetime(days[keep], unit="D").year
    return {
        "days": int(keep.sum()),
        "yen": round(float(total[-1])),
        "by_year": {int(y): round(float(yen[years == y].sum())) for y in sorted(set(years))},
        "max_dd_yen": round(
            float(np.max(np.maximum.accumulate(np.r_[0, total]) - np.r_[0, total]))
        ),
        "worst_day_yen": round(float(yen.min())),
        "t_hac": round(float(hac_tstat(yen)["t"]), 2),
    }


# {
#   "責務": {"main": "向きを逆に読み、持ちっぱなしとの差、ずらした向きの対照、遅らせた執行、日経の向きの条件を測る"},
#   "引数": [],
#   "戻り値": [],
#   "副作用": ["JSONを書きます", "標準出力へ要約を書きます"]
# }
def main() -> None:
    ap = argparse.ArgumentParser(description="株価指数の模型の流れの逆読み")
    ap.add_argument("--db", type=Path, required=True)
    ap.add_argument("--stream", type=Path, default=Path("results/streams/ml_walkforward.csv"))
    ap.add_argument("--out", type=Path, default=Path("results/analysis/ml_eqidx_reverse.json"))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    table = pd.read_csv(args.stream)
    t = table[(table.stream == STREAM) & (table.day <= CUT)]
    days, pnl, trades = t.day.to_numpy(), t.pnl_bp.to_numpy(), t.trades.to_numpy()
    m = moves(load_prices(args.db), days)
    got = decode_with_holidays(pnl, m["cc"], trades, FLIP_BP, 0.002)
    use = got.matched
    near_all = np.r_[False, np.diff(days) <= 5]
    holiday = trades < len(SYMBOLS)
    eval_days = days >= START
    decode = {
        "days": int(len(t)),
        "matched": int(use.sum()),
        "ambiguous": int(got.ambiguous.sum()),
        "eval_days": int(eval_days.sum()),
        "eval_matched": int((use & eval_days).sum()),
        "holiday_days": int(holiday.sum()),
        "holiday_matched": int((use & holiday).sum()),
        "unmatched_yen_eval": round(float(pnl[eval_days & ~use].sum() * YEN_PER_BP)),
        "stream_yen_eval": round(float(pnl[eval_days].sum() * YEN_PER_BP)),
    }
    days, pnl, pos = days[use], pnl[use], got.signs[use]
    m = {k: v[use] for k, v in m.items()}
    # 先頭の日で休みの銘柄は向きが分からないので、買いと置く
    pos = np.where(pos == 0, 1, pos)
    flips = np.r_[0, (np.diff(pos, axis=0) != 0).sum(axis=1)]
    near = near_all[use]
    count = np.isfinite(m["cc"]).sum(axis=1)
    decode["cost_equals_flips"] = round(
        float((np.abs(got.cost[use] - flips * FLIP_BP / count) < 0.01)[near].mean()), 4
    )
    report = {"decode": decode}
    ev = days >= START
    hold = np.ones_like(pos)
    lagged = np.vstack([pos[:1], pos[:-1]])
    for label, sel in (("full", np.ones(len(days), bool)), ("eval", ev)):
        d, p, r = days[sel], pos[sel], m["cc"][sel]
        model, base = net(p, r), net(hold[sel], r)
        beta = float(np.cov(model, base)[0, 1] / base.var(ddof=1))
        shifts = [
            net(np.roll(p, k, axis=0), r).mean() for k in range(MIN_SHIFT, len(p) - MIN_SHIFT)
        ]
        report[label] = {
            "model": summary(model, d),
            "hold": summary(base, d),
            "model_minus_hold": summary(model - base, d),
            "beta_to_hold": round(beta, 3),
            "alpha_after_beta": summary(model - beta * base, d),
            "shift_null_p": round(
                float((1 + sum(s >= model.mean() for s in shifts)) / (1 + len(shifts))), 4
            ),
            "next_open_model": summary(net(p, m["next_open"][sel]), d),
            "next_open_hold": summary(net(hold[sel], m["next_open"][sel]), d),
            "lag_one_day": summary(net(lagged[sel], r), d),
            "long_share": dict(
                zip(SYMBOLS, np.round((p > 0).mean(axis=0), 3).tolist(), strict=True)
            ),
        }
    # 日経の建玉は前の日本の引け(UTC6時)に始まる。後で引ける米国の前の日の値動きで向きが変わるかを見る
    all_moves = moves(load_prices(args.db), t.day.to_numpy())["cc"][use]
    open_n = np.isfinite(all_moves[:, SYMBOLS.index("^N225")])
    prev = np.vstack([all_moves[:1] * np.nan, all_moves[:-1]])
    n225 = pos[:, SYMBOLS.index("^N225")] > 0
    cond = {}
    for key in ("^GSPC", "^IXIC", "^N225"):
        x = prev[:, SYMBOLS.index(key)]
        cond[key] = {
            "long_share_after_up": round(float(n225[near & open_n & (x > 0)].mean()), 3),
            "long_share_after_down": round(float(n225[near & open_n & (x < 0)].mean()), 3),
        }
    report["nikkei_long_by_previous_day"] = cond
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
