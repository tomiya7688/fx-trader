# {
#   "責務": {
#     "leadlag_ticks1s": "1秒に集計した約定(data/ticks1s)から、Binance→GMOの先行遅行の合図・入り・出を再現し、費用の仮定を後から掛けられる総損益(bp)の取引を作る"
#   },
#   "補足": [
#     "合図: 窓W秒の動き(jump=対数価格の変化、flow=買い数量-売り数量の合計)が、直前3600秒の同じ量の標準偏差のthr倍を超えた向き。cx_run.py と同じ判定です",
#     "入り: 合図の秒からlag秒後以降、5秒以内の最初の『同じ向きのGMO約定』の秒。価格は、その秒の最初の約定(buy_first / sell_first)",
#     "出: 入りからhold秒後以降、5秒以内の最初の『逆向きのGMO約定』の秒。価格は、その秒の最初の約定",
#     "重なり: 前の取引の合図からhold+lag+5秒の間は新しい合図を無視します(cx_run.py と同じ)",
#     "返す損益は、費用を引く前の総損益(bp)です。手数料とスプレッドの仮定は apply_cost で別々に掛けます",
#     "取引日の境界は日本時間7:00です(integration.streams.trading_day と同じ)",
#     "設計は docs/features/crypto-streams.md の『通年の再測定』の節です"
#   ]
# }
import calendar
from pathlib import Path

import numpy as np
import pandas as pd

TRAIL = 3600
MAX_WAIT = 5
DAY_SHIFT_S = 2 * 3600


# {
#   "責務": {"month_range": "年月の文字列を、UTCの開始秒と終了秒(排他)にする"},
#   "引数": {"month": "'2025-06' の形"},
#   "戻り値": {"range": "(開始秒, 終了秒)"}
# }
def month_range(month: str) -> tuple[int, int]:
    y, m = int(month[:4]), int(month[5:7])
    start = calendar.timegm((y, m, 1, 0, 0, 0))
    ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
    return start, calendar.timegm((ny, nm, 1, 0, 0, 0))


# {
#   "責務": {"trading_day_of": "UTC秒を、日本時間7:00境の取引日の番号(1970-01-01を0)にする"},
#   "引数": {"t": "UTC秒(整数か配列)"},
#   "戻り値": {"day": "取引日の番号"}
# }
def trading_day_of(t):
    return (np.asarray(t, dtype=np.int64) + DAY_SHIFT_S) // 86400


# {
#   "責務": {"load_grid": "1秒集計のnpz(月ごと)を読み、[t0, t1)の1秒ごとの配列にそろえる。データの無い秒は欠け(価格はnan、数量・数は0)"},
#   "引数": {"root": "data/ticks1s", "name": "フォルダ名(gmo_BTC_JPY、bn_BTCUSDT など)", "t0": "開始秒", "t1": "終了秒(排他)", "fields": "読む列の名前"},
#   "戻り値": {"grid": "列名→長さt1-t0の配列。ファイルが1つも無ければNone"}
# }
def load_grid(root: Path, name: str, t0: int, t1: int, fields: tuple[str, ...]):
    n = t1 - t0
    price = ("last", "buy_first", "buy_last", "sell_first", "sell_last")
    out = {f: (np.full(n, np.nan) if f in price else np.zeros(n)) for f in fields}
    got = False
    cur = pd.Timestamp(t0, unit="s").to_period("M")
    last = pd.Timestamp(t1 - 1, unit="s").to_period("M")
    while cur <= last:
        f = Path(root) / name / f"{cur.year}-{cur.month:02d}.npz"
        if f.exists():
            z = np.load(f)
            tt = z["t"]
            ok = (tt >= t0) & (tt < t1)
            if ok.any():
                got = True
                idx = (tt[ok] - t0).astype(np.int64)
                for fl in fields:
                    out[fl][idx] = z[fl][ok]
        cur += 1
    return out if got else None


# {
#   "責務": {"window_signal": "窓の量が、直前TRAIL秒の同じ量の標準偏差のthr倍を超えた向き(+1/-1/0)と、その強さzを返す"},
#   "引数": {"x": "窓で見る量の累積(jumpは対数価格、flowは正味の数量の累積)。欠けはnan", "w": "窓(秒)", "thr": "閾値の倍数", "min_periods": "標準偏差に要る有効な数"},
#   "戻り値": {"result": "(sig int8, z float, sd float)。sdは直前の窓の変化の標準偏差(対数価格ならそのまま)"}
# }
def window_signal(x: np.ndarray, w: int, thr: float, min_periods: int = 3000):
    pw = np.full(len(x), np.nan)
    pw[w:] = x[w:] - x[:-w]
    sd = pd.Series(pw).rolling(TRAIL, min_periods=min_periods).std().shift(1).to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        z = np.abs(pw) / sd
        sig = np.where(np.abs(pw) > thr * sd, np.sign(pw), 0)
    bad = np.isnan(sd) | np.isnan(pw) | (sd <= 0)
    sig[bad] = 0
    return sig.astype(np.int8), z, sd


# {
#   "責務": {"leader_series": "先行側(Binance)の1秒の配列から、jumpとflowの累積量を作る"},
#   "引数": {"grid": "load_gridの結果(last, buy_qty, sell_qty)", "kind": "'jump'か'flow'"},
#   "戻り値": {"x": "窓の量の累積。jumpは対数価格(60秒までの欠けは直前値で埋め、それ以上はnan)"}
# }
def leader_series(grid: dict, kind: str) -> np.ndarray:
    if kind == "jump":
        px = pd.Series(grid["last"]).ffill(limit=60).to_numpy()
        return np.log(px)
    net = grid["buy_qty"].astype(np.float64) - grid["sell_qty"]
    return np.cumsum(net)


# {
#   "責務": {"next_index": "各秒以降で最初に約定のある秒の番号(無ければ巨大な値)"},
#   "引数": {"n_trades": "秒ごとの約定数"},
#   "戻り値": {"nxt": "整数配列"}
# }
def next_index(n_trades: np.ndarray) -> np.ndarray:
    big = np.iinfo(np.int64).max // 4
    idx = np.where(n_trades > 0, np.arange(len(n_trades), dtype=np.int64), big)
    return np.minimum.accumulate(idx[::-1])[::-1]


# {
#   "責務": {"simulate_grid": "合図から、GMOの1秒集計で入り・出を再現して取引を作る(重なりは cx_run.py と同じ規則)"},
#   "引数": {
#     "sig": "秒ごとの向き(+1/-1/0)", "gmo": "load_gridの結果(buy_first, buy_n, sell_first, sell_n)",
#     "lag": "合図から入るまでの遅れ(秒)", "hold": "保有秒", "i0": "合図を受ける最初の秒の番号", "i1": "合図を受ける最後の秒の番号(排他)"
#   },
#   "戻り値": {"trades": "辞書: sig(合図の番号), entry(入りの番号), exit(出の番号), gross(総損益bp), dir(+1/-1)"}
# }
def simulate_grid(sig: np.ndarray, gmo: dict, lag: int, hold: int, i0: int, i1: int) -> dict:
    nb, ns = next_index(gmo["buy_n"]), next_index(gmo["sell_n"])
    bp, sp = gmo["buy_first"], gmo["sell_first"]
    rows = {"sig": [], "entry": [], "exit": [], "gross": [], "dir": []}
    last = -(10**9)
    n = len(sig)
    for i in np.flatnonzero(sig[i0:i1]) + i0:
        if i - last < hold + lag + MAX_WAIT:
            continue
        up = sig[i] > 0
        te = i + lag
        if te >= n:
            continue
        j = int((nb if up else ns)[te])
        if j - te > MAX_WAIT or j >= n:
            continue
        tx = j + hold
        if tx >= n:
            continue
        k = int((ns if up else nb)[tx])
        if k - tx > MAX_WAIT or k >= n:
            continue
        entry, exit_ = (bp[j], sp[k]) if up else (sp[j], bp[k])
        if not (entry > 0 and exit_ > 0):
            continue
        rows["sig"].append(i)
        rows["entry"].append(j)
        rows["exit"].append(k)
        rows["gross"].append(float(np.log(exit_ / entry)) * (1 if up else -1) * 1e4)
        rows["dir"].append(1 if up else -1)
        last = i
    return {k: np.asarray(v) for k, v in rows.items()}


# {
#   "責務": {"apply_cost": "総損益から、手数料とスプレッドの仮定を引く"},
#   "引数": {"gross": "総損益(bp)", "fee_one_way_bp": "片道の手数料(bp、往復は2倍)", "spread_bp": "スプレッドの実測の中央値(bp)", "spread_share": "往復で引くスプレッドの割合(0=引かない、0.5=半額、1=全額)"},
#   "戻り値": {"net": "費用後の損益(bp)"}
# }
def apply_cost(gross, fee_one_way_bp: float, spread_bp: float, spread_share: float):
    return np.asarray(gross, dtype=float) - 2.0 * fee_one_way_bp - spread_share * spread_bp


# {
#   "責務": {"daily_pnl": "取引ごとの損益を、取引日ごとの合計と取引数にする"},
#   "引数": {"days": "取引ごとの取引日", "pnl": "取引ごとの損益"},
#   "戻り値": {"table": "(日の配列, 損益の合計, 取引数)。日の昇順"}
# }
def daily_pnl(days: np.ndarray, pnl: np.ndarray):
    if len(days) == 0:
        return np.array([], dtype=np.int64), np.array([]), np.array([], dtype=np.int64)
    u, inv = np.unique(days, return_inverse=True)
    return u, np.bincount(inv, pnl, minlength=len(u)), np.bincount(inv, minlength=len(u))


# {
#   "責務": {"win_stats": "日損益の系列から、日の勝率・Wilson下限・日シャープなどを測る。稼働日を分母にした値と、期間の全日(欠け・取引の無い日も分母)を分母にした値の両方を出す"},
#   "引数": {"x": "稼働日の日損益(bp)", "n_cal": "期間の全日数(欠けた日を含む)。Noneなら全日の値は出さない"},
#   "戻り値": {"m": "辞書(days, wins, win, lo, mean, sharpe, worst, cal_win, cal_lo)。稼働日が無ければdays=0だけ"}
# }
def win_stats(x, n_cal: int | None = None) -> dict:
    from fx_trader.engine.retests import wilson_lower

    x = np.asarray(x, dtype=float)
    n = len(x)
    if n == 0:
        return {"days": 0}
    wins = int((x > 0).sum())
    sd = float(x.std())
    m = {
        "days": n, "wins": wins, "win": wins / n, "lo": max(wilson_lower(wins, n), 0.0),
        "mean": float(x.mean()), "sharpe": float(x.mean() / sd) if sd > 0 else float("nan"),
        "worst": float(x.min()),
    }  # fmt: skip
    if n_cal:
        m["cal_win"] = wins / n_cal
        m["cal_lo"] = max(wilson_lower(wins, n_cal), 0.0)
    return m


# {
#   "責務": {"equal_weight": "日×流れの損益表(稼働しない日はnan)から、その日に稼働した流れの平均(等配分)の日損益を作る"},
#   "引数": {"panel": "日×流れの配列。取引の無い日はnan"},
#   "戻り値": {"ew": "日ごとの等配分の損益。1本も稼働しない日はnan"}
# }
def equal_weight(panel: np.ndarray) -> np.ndarray:
    n = np.isfinite(panel).sum(1)
    s = np.nansum(panel, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, s / np.maximum(n, 1), np.nan)
