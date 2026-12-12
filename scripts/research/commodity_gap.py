# ruff: noqa: E501
# {
#   "責務": {"commodity_gap": "休場中(週末・日次休み・祝日)のトークン・暗号資産の動きが、再開時の元の相場のギャップを予測するか(予測力)と、再開後に残る未解消分で取引できるか(費用後)を測り、JSONで出す"},
#   "補足": [
#     "ギャップ=再開の最初の足の終値/閉じる前の最後の終値-1(bp)。X=同じ区間のトークンの動き(bp)。分足の対象は金(HistData)・ドル円・豪ドル円(FXCM)。日足の対象は日経・日経ETF・金ETF・S&P500(Yahoo日足、始値の時刻つき)",
#     "予測力: 回帰の傾きは過去の標本だけ(expanding_forecast)。方向の正解率・自信(|予測|の上位割合)別の正解率・相関",
#     "取引: 再開後 delay 分に入り、h分(日足は当日の終わり)持つ。未解消分e=beta*X-ギャップの向きに建てる。費用はcost bp(往復)を引く",
#     "使い方: python3 -I commodity_gap.py 出力JSON"
#   ]
# }
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import commodity_lib as L  # noqa: E402
from commodity_leadlag import summarize  # noqa: E402

from fx_trader.analysis import token_basis as tb  # noqa: E402


# {
#   "責務": {"events_minute": "分足の対象の隙間ごとに、ギャップ・トークンの動き・再開後の動きを出す"},
#   "引数": {"tm": "対象の分", "tv": "対象の価格", "km": "トークンの分", "kv": "トークンの価格", "kind": "weekend/break/holiday/all", "delay": "再開後の入りの遅れ(分)", "hold": "保有(分)", "max_stale": "トークン価格の古さの許容(分)"},
#   "戻り値": {"ev": "列: 再開の分, ギャップbp, X bp, 再開後のbp"}
# }
def events_minute(tm, tv, km, kv, kind, delay, hold, max_stale=120):
    e = tb.gap_events(tm, 30)
    sel = {
        "weekend": e[:, 2] >= 2400,
        "holiday": (e[:, 2] >= 720) & (e[:, 2] < 2400),
        "break": e[:, 2] < 720,
        "all": e[:, 2] >= 0,
    }[kind]
    e = e[sel]
    rows = []
    for c, o, gapmin in e:
        i = np.searchsorted(tm, o)
        j = np.searchsorted(tm, o + delay)
        k = np.searchsorted(tm, o + delay + hold)
        if k >= len(tm) or tm[j] != o + delay or tm[k] != o + delay + hold:
            post = np.nan
        else:
            post = np.log(tv[k] / tv[j]) * 1e4
        gap = np.log(tv[i] / tv[np.searchsorted(tm, c)]) * 1e4
        # トークンは、閉じる分と再開の最初の分の値(その分以前の最後の取引)で動きを測る
        a = tb.last_at(km, kv, [c, o], max_stale)
        x = np.log(a[1] / a[0]) * 1e4 if np.all(np.isfinite(a)) else np.nan
        rows.append((o, gap, x, post))
    return np.array(rows)


# {
#   "責務": {"events_daily": "日足の対象(始値の時刻つき)の、金曜の終値→月曜の始値のギャップと、トークンの動き、月曜の始値→終値の動きを出す"},
#   "引数": {"sym": "Yahooの銘柄", "km": "トークンの分", "kv": "トークンの価格", "tokyo": "東京の市場か(終わりの時刻が違う)"},
#   "戻り値": {"ev": "列: 月曜の始値の分, ギャップbp, X bp, 月曜の始値→終値bp"}
# }
def events_daily(sym, km, kv, tokyo):
    c = sqlite3.connect(
        f"file:{(L.REPO / 'data' / 'yahoo_aux.sqlite3').as_posix()}?mode=ro&immutable=1", uri=True
    )
    r = c.execute(
        "select start_ms, open, close from bars where source='yahoo_1d' and symbol=? and timeframe='1m' order by start_ms",
        (sym,),
    ).fetchall()
    t = np.array([x[0] // 60000 for x in r], dtype=np.int64)
    o = np.array([float(x[1]) for x in r])
    cl = np.array([float(x[2]) for x in r])
    # 閉じる時刻(UTC分): 東京は始値+6h(2024-11以降は+6.5h)、米国は+6.5h(夏冬とも始値から)
    dur = (
        np.where(
            t * 60 >= np.datetime64("2024-11-05").astype("datetime64[s]").astype("int64"), 390, 360
        )
        if tokyo
        else np.full(len(t), 390)
    )
    cm = t + dur
    rows = []
    for i in range(1, len(t)):
        d0 = np.datetime64(int(t[i - 1]) * 60, "s").astype("datetime64[D]")
        d1 = np.datetime64(int(t[i]) * 60, "s").astype("datetime64[D]")
        if (d1 - d0).astype(int) < 3 or (d1 - d0).astype(int) > 4:
            continue
        a = tb.last_at(km, kv, [cm[i - 1], t[i]], 720)
        x = np.log(a[1] / a[0]) * 1e4 if np.all(np.isfinite(a)) else np.nan
        rows.append((t[i], np.log(o[i] / cl[i - 1]) * 1e4, x, np.log(cl[i] / o[i]) * 1e4))
    return np.array(rows)


# {
#   "責務": {"evaluate": "イベント表から、予測力(方向の正解率・自信別・相関・傾き)と、未解消分の取引(費用後)を出す"},
#   "引数": {"ev": "events_* の出力", "cost": "往復の費用(bp)", "min_n": "予測を始める標本数", "n_trials": "試した数"},
#   "戻り値": {"d": "予測力と取引の指標"}
# }
def evaluate(ev, cost, min_n=30, n_trials=1):
    if len(ev) < min_n + 10:
        return {"n_events": int(len(ev))}
    t, gap, x, post = ev.T
    pred, beta = tb.expanding_forecast(x, gap, min_n)
    ok = np.isfinite(pred) & np.isfinite(gap)
    corr = float(
        np.corrcoef(x[np.isfinite(x) & np.isfinite(gap)], gap[np.isfinite(x) & np.isfinite(gap)])[
            0, 1
        ]
    )
    b_all = float(np.sum(x[np.isfinite(x)] * gap[np.isfinite(x)]) / np.sum(x[np.isfinite(x)] ** 2))
    acc_all = float(np.mean(np.sign(pred[ok]) == np.sign(gap[ok])))
    order = np.argsort(-np.abs(pred[ok]))
    cor = (np.sign(pred[ok]) == np.sign(gap[ok]))[order]
    byc = {str(c): float(cor[: max(1, int(len(cor) * c))].mean()) for c in (0.5, 0.2, 0.1)}
    # 予測力の説明量: 1 - 分散(ギャップ - 予測)/分散(ギャップ)
    r2 = float(1 - np.var(gap[ok] - pred[ok]) / np.var(gap[ok]))
    out = {
        "n_events": int(len(ev)),
        "corr_x_gap": corr,
        "beta_full": b_all,
        "dir_acc_walkforward": acc_all,
        "acc_by_cov": byc,
        "r2_walkforward": r2,
        "n_pred": int(ok.sum()),
        "gap_abs_mean_bp": float(np.nanmean(np.abs(gap))),
    }
    # 未解消分の取引: e = beta*X - gap(傾きは過去だけ)。betaが無い所は見送り
    e = pred - gap
    okp = np.isfinite(e) & np.isfinite(post)
    res = {}
    for thr in (0, 5, 10, 20):
        s = okp & (np.abs(e) > thr)
        if s.sum() < 10:
            res[f"thr{thr}"] = {"n": int(s.sum())}
            continue
        net = np.sign(e[s]) * post[s] - cost
        res[f"thr{thr}"] = summarize(
            t[s], net, (np.sign(e[s]) * post[s] > 0).astype(float), np.abs(e[s]), n_trials
        )
        res[f"thr{thr}"]["corr_e_post"] = float(np.corrcoef(e[s], post[s])[0, 1])
    out["resid_trade"] = res
    return out


if __name__ == "__main__":
    out = {}
    gold = L.gold_spot_1m()
    usdjpy = L.db_1m("fxcm", "USD_JPY")
    audjpy = L.db_1m("fxcm", "AUD_JPY")
    toks = {
        "PAXGUSDT": L.binance_1m("spot", "PAXGUSDT"),
        "XAUTUSDT": L.binance_1m("spot", "XAUTUSDT"),
        "BTCUSDT": L.binance_1m("spot", "BTCUSDT"),
        "ETHUSDT": L.binance_1m("spot", "ETHUSDT"),
    }
    dm, dp = L.last_per_minute(*L.dai_ticks())
    toks["DAI_JPY"] = (dm, dp)
    targets = {"GOLD": gold, "USDJPY": usdjpy, "AUDJPY": audjpy}
    plan = {
        "GOLD": ["PAXGUSDT", "XAUTUSDT", "BTCUSDT", "ETHUSDT"],
        "USDJPY": ["DAI_JPY", "BTCUSDT", "ETHUSDT"],
        "AUDJPY": ["BTCUSDT", "ETHUSDT"],
    }
    costs = {"GOLD": 3.0, "USDJPY": 1.0, "AUDJPY": 2.0}
    for tg, names in plan.items():
        for nm in names:
            for kind in ("weekend", "break", "holiday"):
                for delay, hold in ((1, 60), (5, 60), (1, 240)):
                    ev = events_minute(*targets[tg], *toks[nm], kind, delay, hold)
                    # 試した数: 対象・トークン・種類・遅れ・閾値の組(この表の全部)
                    out[f"{tg}<-{nm}|{kind}|d{delay}h{hold}"] = evaluate(
                        ev, costs[tg], 30 if kind == "weekend" else 60, 120
                    )
        print("done", tg, flush=True)
    # 日足の対象(BTC・ETHの週末の動き→月曜の始値のギャップ。月曜の始値→終値の取引)
    for sym, tokyo, cost in (
        ("^N225", True, 5.0),
        ("1321.T", True, 5.0),
        ("^GSPC", False, 3.0),
        ("^IXIC", False, 3.0),
        ("QQQ", False, 3.0),
    ):
        for nm in ("BTCUSDT", "ETHUSDT"):
            ev = events_daily(sym, *toks[nm], tokyo)
            out[f"{sym}<-{nm}|weekend|daily"] = evaluate(ev, cost, 30, 120)
    # Yahoo取得済みの金ETF(1328.T)
    Path(sys.argv[1]).write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    print("ALL", flush=True)
