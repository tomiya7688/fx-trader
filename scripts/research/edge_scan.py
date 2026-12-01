# 日の勝率に効く型の広い探索(為替の時間帯・イベント・暦・日足・急変、株/指数の日足)
# 使い方: python3 scripts/research/edge_scan.py OUT_DIR
# 入力: 5分格子のnpz(SCAN_DIR)、data/external.sqlite3(イベント)、data/yahoo_aux.sqlite3(日足)
# 出力: OUT_DIR/edge_report.json, edge_streams_all.csv, edge_streams_sel.csv
# 仕様の選び方は3通り: 開発(2012〜2021)で選び2022〜で測る / 全期間で選ぶ / 四半期ごとに過去だけで選ぶ(歩進)
import json
import math
import sqlite3
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from fx_trader.integration.streams import Stream, save_streams  # noqa: E402

warnings.filterwarnings("ignore")
SCAN = Path("/tmp/claude-0/-home-user/542180d4-9a8c-552a-9dd0-a147fbbb56de/scratchpad/scan")
ROOT = Path(__file__).resolve().parents[2]
PAIRS = ["USD_JPY", "EUR_JPY", "GBP_JPY", "AUD_JPY", "NZD_JPY", "CAD_JPY"]
B, DAY, SH = 300000, 86_400_000, 7_200_000
DEV_END = 18993  # 2022-01-01の取引日番号。これより前が開発
FX_COST, EQ_COST = 1.0, 3.0  # 往復bp。為替は実測スプレッド約0.45bpの2倍強(余裕)
WF_START = 16801  # 2016-01-01。歩進の最初の四半期
DELAYS = (0, 1, 3, 6)  # 約定の遅れ(5分足の本数)。基準は1


# {"責務": {"jst_date": "取引日番号を日付にする"}, "引数": {"d": "取引日番号の配列"}, "戻り値": {"dates": "pandasの日時"}}
def jst_date(d):
    return pd.to_datetime(np.asarray(d, dtype="int64"), unit="D")


# {"責務": {"load_fx": "5分格子の対数価格を6ペア分そろえて読む"}, "戻り値": {"t0": "先頭の時刻(ms)", "lc": "6×本数の対数価格"}}
def load_fx():
    zs = [np.load(SCAN / f"{p}.npz") for p in PAIRS]
    n = min(len(z["close"]) for z in zs)
    t0 = {int(z["t0"]) for z in zs}
    assert len(t0) == 1, "格子の先頭がそろっていません"
    return t0.pop(), np.stack([np.log(z["close"][:n]) for z in zs])


T0, LC = load_fx()
NB = LC.shape[1]
D0 = (T0 + SH) // DAY + 1
DN = (T0 + NB * B + SH) // DAY - 1
DAYS = np.arange(D0, DN + 1)
I0 = (DAYS * DAY - SH - T0) // B  # 各取引日の7:00(日本時間)の本数番号


# {"責務": {"pool": "6ペアの値を平均する(有効が3ペア未満ならNaN)"}, "引数": {"x": "先頭軸がペアの配列"}, "戻り値": {"y": "平均"}}
def pool(x):
    cnt = np.isfinite(x).sum(0)
    return np.where(cnt >= 3, np.nanmean(x, 0), np.nan)


# {"責務": {"px": "対数価格を本数番号で引く(範囲外はNaN)"}, "引数": {"i": "本数番号の配列"}, "戻り値": {"v": "6×形状の対数価格"}}
def px(i):
    i = np.asarray(i)
    ok = (i >= 0) & (i < NB)
    return np.where(ok[None], LC[:, np.clip(i, 0, NB - 1)], np.nan)


# {"責務": {"ret": "入りと出の本数番号から、ペアごとの値動き(bp)を出す"}, "戻り値": {"r": "6×形状"}}
def ret(ie, ix):
    return (px(ix) - px(ie)) * 1e4


# {"責務": {"ffill_daily": "日の始値(7:00)の対数価格を、休場日は直前の値で埋めて返す"}, "戻り値": {"v": "6×日数"}}
def ffill_daily(off=0):
    v = px(I0 + off)
    df = pd.DataFrame(v.T).ffill()
    return df.values.T


# ---------------------------------------------------------------- 流れ(家族)の作り方
# 各家族は dict(days, G, specs, cost, S) を返す。G=向きを掛ける前の粗い日損益(bp)で、取引の無い日はNaN。


# {"責務": {"fam_tod": "日本時間の時間帯×保有時間の方向性(符号は後で選ぶ)"}, "引数": {"delay": "遅れの本数"}, "戻り値": {"fam": "家族"}}
def fam_tod(delay=1):
    starts = np.arange(0, 288, 6)
    holds = [6, 12, 24, 48]
    ie = I0[:, None] + starts[None, :] + delay
    cols, specs = [], []
    for h in holds:
        cols.append(pool(ret(ie, ie + h)))
        specs += [f"tod 開始{((420 + s * 5) % 1440) // 60:02d}:{((420 + s * 5) % 60):02d}JST 保有{h * 5}分" for s in starts]
    G = np.concatenate(cols, 1)
    return dict(days=DAYS, G=G, specs=specs, cost=FX_COST, S=None, starts=np.tile(starts, len(holds)))


_CACHE = {}


# {"責務": {"tod_cached": "時間帯の家族を遅れごとに使い回す"}, "戻り値": {"fam": "家族"}}
def tod_cached(delay):
    if delay not in _CACHE:
        _CACHE[delay] = fam_tod(delay)
    return _CACHE[delay]


# {"責務": {"day_filters": "暦の日の条件(五十日・月末・月初・金曜・月曜)の真偽を返す"}, "戻り値": {"f": "名前→日数の真偽配列"}}
def day_filters():
    dt = jst_date(DAYS)
    wd = dt.weekday.values
    dom = dt.day.values
    bd = pd.Series(wd < 5, index=dt)
    ym = dt.to_period("M")
    rank_from_start = bd.groupby(ym).cumsum().values
    rank_from_end = bd[::-1].groupby(ym[::-1]).cumsum().values[::-1]
    return {
        "五十日(5,10,15,20,25,30日)": np.isin(dom, [5, 10, 15, 20, 25, 30]) & (wd < 5),
        "月末2営業日": (rank_from_end <= 2) & (wd < 5),
        "月初3営業日": (rank_from_start <= 3) & (wd < 5),
        "金曜": wd == 4,
        "月曜": wd == 0,
    }


# {"責務": {"fam_cal": "暦の条件の日だけ、1時間刻みの時間帯×保有を取る"}, "戻り値": {"fam": "家族"}}
def fam_cal(delay=1):
    base = tod_cached(delay)
    keep = np.where(base["starts"] % 12 == 0)[0]
    cols, specs = [], []
    for name, m in day_filters().items():
        g = base["G"][:, keep].copy()
        g[~m] = np.nan
        cols.append(g)
        specs += [f"cal[{name}] " + base["specs"][k][4:] for k in keep]
    return dict(days=DAYS, G=np.concatenate(cols, 1), specs=specs, cost=FX_COST, S=None)


# {"責務": {"load_events": "指標イベントの時刻(ms)を種類別に読む"}, "戻り値": {"ev": "種類→時刻の配列"}}
def load_events():
    c = sqlite3.connect(f"file:{ROOT / 'data/external.sqlite3'}?mode=ro", uri=True)
    ev = {}
    for k, t in c.execute("select kind, ts_ms from events order by ts_ms"):
        ev.setdefault(k, []).append(t)
    return {k: np.array(v, dtype=np.int64) for k, v in ev.items()}


# {"責務": {"fam_event": "指標の前のドリフトと、発表後の固定向き・初動に追随(逆なら符号で反転)"}, "戻り値": {"fam": "家族"}}
def fam_event(delay=1):
    ev = load_events()
    nd = len(DAYS)
    cols, specs, scol = [], [], []
    for kind, ts in ev.items():
        ie = np.round((ts - T0) / B).astype(np.int64)
        day = (ts + SH) // DAY
        ok = (ie > 300) & (ie < NB - 100) & (day >= D0) & (day <= DN)
        ie, day = ie[ok], day[ok]
        rows = day - D0
        first = (px(ie + 2) - px(ie - 1)) * 1e4  # 初動(事象の5分前〜10分後)
        defs = []
        for m in (12, 24, 48, 96):
            defs.append((f"pre{m * 5}分前→発表直前", pool(ret(ie - m + delay, ie - 1)), None))
        for h in (6, 12, 24, 48):
            r = ret(ie + 3 + delay, ie + 3 + delay + h)
            defs.append((f"後 固定向き 保有{h * 5}分", pool(r), None))
            defs.append((f"後 初動追随 保有{h * 5}分", pool(np.sign(first) * r), pool(np.abs(first))))
        for name, g, s in defs:
            col = np.full(nd, np.nan)
            sc = np.full(nd, np.nan)
            col[rows] = g
            if s is not None:
                sc[rows] = s
            cols.append(col)
            scol.append(sc)
            specs.append(f"event[{kind}] {name}")
    return dict(days=DAYS, G=np.stack(cols, 1), specs=specs, cost=FX_COST, S=np.stack(scol, 1))


# {"責務": {"cand_h": "保有がh日の時、h日おきの日だけ建てる(重なりを避ける)"}, "戻り値": {"m": "真偽"}}
def cand_h(h):
    return (DAYS % h) == 0


# {"責務": {"fam_daily": "日足の傾向追随(ペアごとの向き)・相対の強弱・常に買い(キャリー代理)"}, "戻り値": {"fam": "家族"}}
def fam_daily(delay=1):
    sig_px = ffill_daily(23)  # 8:55の価格(入りの前に分かる)
    ie0 = I0 + 24 + delay
    cols, specs, scol = [], [], []
    for k in (1, 2, 3, 5, 10, 20, 60):
        sg = np.full_like(sig_px, np.nan)
        sg[:, k:] = (sig_px[:, k:] - sig_px[:, :-k]) * 1e4
        for h in (1, 3, 5):
            r = ret(ie0, ie0 + 288 * h)
            g = pool(np.sign(sg) * r)
            s = pool(np.abs(sg))
            g[~cand_h(h)] = np.nan
            cols.append(g)
            scol.append(s)
            specs.append(f"daily 傾向追随(ペアごと) {k}日 保有{h}日")
    for k in (1, 5, 20, 60):
        sg = np.full_like(sig_px, np.nan)
        sg[:, k:] = (sig_px[:, k:] - sig_px[:, :-k]) * 1e4
        for h in (1, 5):
            r = ret(ie0, ie0 + 288 * h)
            rk = np.where(np.isfinite(sg), sg, np.nan)
            ok = np.isfinite(rk).sum(0) == 6
            top = np.nanargmax(np.where(np.isfinite(rk), rk, -1e18), 0)
            bot = np.nanargmin(np.where(np.isfinite(rk), rk, 1e18), 0)
            ar = np.arange(r.shape[1])
            g = (r[top, ar] - r[bot, ar]) / 2
            g = np.where(ok, g, np.nan)
            g[~cand_h(h)] = np.nan
            cols.append(g)
            scol.append(np.where(ok, np.nanstd(np.where(np.isfinite(rk), rk, np.nan), 0), np.nan))
            specs.append(f"daily 相対強弱(強を買い弱を売り) {k}日 保有{h}日")
    g = pool(ret(ie0, ie0 + 288))
    cols.append(g)
    scol.append(np.full(len(g), np.nan))
    specs.append("daily 常に買い(キャリー代理、スワップ除く) 保有1日")
    return dict(days=DAYS, G=np.stack(cols, 1), specs=specs, cost=FX_COST, S=np.stack(scol, 1))


# {"責務": {"fam_jpyfactor": "円の共通因子(6ペアの平均の動き)の傾向追随"}, "戻り値": {"fam": "家族"}}
def fam_jpyfactor(delay=1):
    sig_px = ffill_daily(23)
    ie0 = I0 + 24 + delay
    cols, specs, scol = [], [], []
    for k in (1, 2, 3, 5, 10, 20, 60):
        sg = np.full_like(sig_px, np.nan)
        sg[:, k:] = (sig_px[:, k:] - sig_px[:, :-k]) * 1e4
        f = np.nanmean(sg, 0)
        for h in (1, 3, 5):
            g = np.sign(f) * pool(ret(ie0, ie0 + 288 * h))
            g[~cand_h(h)] = np.nan
            cols.append(g)
            scol.append(np.abs(f))
            specs.append(f"jpyfactor 円共通因子の傾向追随 {k}日 保有{h}日")
    return dict(days=DAYS, G=np.stack(cols, 1), specs=specs, cost=FX_COST, S=np.stack(scol, 1))


# {"責務": {"fam_volcomp": "変動の縮小/拡大の局面での前日方向の追随"}, "戻り値": {"fam": "家族"}}
def fam_volcomp(delay=1):
    sig_px = ffill_daily(23)
    d1 = np.abs(np.diff(sig_px, axis=1, prepend=np.nan)) * 1e4
    v5 = pd.DataFrame(d1.T).rolling(5).mean().values.T
    v20 = pd.DataFrame(d1.T).rolling(20).mean().values.T
    ratio = np.nanmean(v5 / v20, 0)
    ie0 = I0 + 24 + delay
    cols, specs, scol = [], [], []
    for cname, cond in (("縮小<0.6", ratio < 0.6), ("縮小<0.8", ratio < 0.8), ("拡大>1.5", ratio > 1.5), ("拡大>2.0", ratio > 2.0)):
        for k in (1, 3):
            sg = np.full_like(sig_px, np.nan)
            sg[:, k:] = (sig_px[:, k:] - sig_px[:, :-k]) * 1e4
            f = np.nanmean(sg, 0)
            for h in (1, 3):
                g = np.sign(f) * pool(ret(ie0, ie0 + 288 * h))
                g[~cond | ~cand_h(h)] = np.nan
                cols.append(g)
                scol.append(np.abs(f))
                specs.append(f"volcomp {cname} 直近{k}日の向き追随 保有{h}日")
    return dict(days=DAYS, G=np.stack(cols, 1), specs=specs, cost=FX_COST, S=np.stack(scol, 1))


# {"責務": {"fam_shock": "5分足の急変(自分の変動の何倍か)の後の追随/反転。ペアごと、重ならない取引"}, "戻り値": {"fam": "家族"}}
def fam_shock(delay=1):
    r5 = np.diff(LC, axis=1, prepend=np.nan)
    sig = pd.DataFrame(r5.T).rolling(288, min_periods=200).std().shift(1).values.T
    cols, specs, scol = [], [], []
    nd = len(DAYS)
    for L in (6, 12, 24):
        move = np.full_like(LC, np.nan)
        move[:, L:] = LC[:, L:] - LC[:, :-L]
        z = move / (sig * math.sqrt(L))
        for th in (2.0, 3.0):
            for h in (12, 24, 48):
                tot = np.zeros(nd)
                cnt = np.zeros(nd)
                sab = np.zeros(nd)
                for p in range(len(PAIRS)):
                    zi = z[p]
                    idx = np.where(np.abs(zi) > th)[0]
                    nxt = -1
                    for i in idx:
                        if i <= nxt or i + 1 + delay + h >= NB:
                            continue
                        e, x = i + 1 + delay, i + 1 + delay + h
                        if not (np.isfinite(LC[p, e]) and np.isfinite(LC[p, x])):
                            continue
                        d = (T0 + i * B + SH) // DAY - D0
                        tot[d] += np.sign(zi[i]) * (LC[p, x] - LC[p, e]) * 1e4
                        cnt[d] += 1
                        sab[d] += abs(zi[i])
                        nxt = x
                g = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)
                cols.append(g)
                scol.append(np.where(cnt > 0, sab / np.maximum(cnt, 1), np.nan))
                specs.append(f"shock {L * 5}分の動き>{th}σ 追随 保有{h * 5}分")
    return dict(days=DAYS, G=np.stack(cols, 1), specs=specs, cost=FX_COST, S=np.stack(scol, 1))


# {"責務": {"load_daily": "yahooの日足(始値・終値)を日付番号で読む"}, "戻り値": {"d": "銘柄→(日付番号, 始値, 終値)"}}
def load_daily():
    c = sqlite3.connect(f"file:{ROOT / 'data/yahoo_aux.sqlite3'}?mode=ro", uri=True)
    out = {}
    for sym in ("^N225", "^GSPC", "^IXIC", "^VIX", "SPY", "QQQ", "1321.T"):
        rows = c.execute("select start_ms, open, close from bars where source='yahoo_1d' and symbol=? order by start_ms", (sym,)).fetchall()
        a = np.array([(r[0] // DAY, float(r[1]), float(r[2])) for r in rows])
        out[sym] = (a[:, 0].astype(int), a[:, 1], a[:, 2])
    return out


# {"責務": {"fam_equity": "日経平均・S&P・ナスダックの日足の寄り引け・夜間・ギャップ・暦(指数の動き。ETFでの実現費用は往復3bpと仮定)"}, "戻り値": {"fam": "家族"}}
def fam_equity(delay=1, mode="index"):
    dd = load_daily()
    us = mode == "us"
    etf = mode in ("us", "jp")
    lo = dd["SPY" if us else "1321.T"][0][0] if etf else min(dd[k][0][0] for k in ("^N225", "^GSPC", "^IXIC", "^VIX"))
    hi = max(dd[k][0][-1] for k in ("^N225", "^GSPC", "^IXIC", "^VIX", "SPY", "1321.T"))
    days = np.arange(lo, hi + 1)

    def arr(sym, which):
        d, o, c = dd[sym]
        x = np.full(len(days), np.nan)
        v = o if which == "o" else c
        m = (d >= lo) & (d <= hi)
        x[d[m] - lo] = v[m]
        return x

    O = {s: arr(s, "o") for s in dd}
    C = {s: arr(s, "c") for s in dd}
    prevc = {s: pd.Series(C[s]).ffill().shift(1).values for s in dd}
    wd = jst_date(days).weekday.values
    dt = jst_date(days)
    dom = dt.day.values
    ym = dt.to_period("M")
    bd = pd.Series(wd < 5, index=dt)
    rs = bd.groupby(ym).cumsum().values
    re_ = bd[::-1].groupby(ym[::-1]).cumsum().values[::-1]
    cal = {"全日": np.ones(len(days), bool), "月曜": wd == 0, "火曜": wd == 1, "水曜": wd == 2, "木曜": wd == 3, "金曜": wd == 4,
           "月末月初(末2初3営業日)": ((rs <= 3) | (re_ <= 2)) & (wd < 5), "五十日": np.isin(dom, [5, 10, 15, 20, 25, 30])}
    cols, specs, scol = [], [], []

    def add(name, g, s=None):
        cols.append(g)
        scol.append(np.full(len(days), np.nan) if s is None else s)
        specs.append(name)

    for inst, nm in ((("SPY", "SPY"), ("QQQ", "QQQ")) if us else ((("1321.T", "日本ETF1321"),) if mode == "jp" else (("^N225", "日経"),))):
        o, c, pc = O[inst], C[inst], prevc[inst]
        tg = {"日中(寄→引)": (c - o) / o * 1e4, "夜間(前引→寄)": (o - pc) / pc * 1e4}
        own_prev = np.full(len(days), np.nan)
        own_prev[1:] = ((c - pc) / pc * 1e4)[:-1]
        vix_ch = np.full(len(days), np.nan)
        vc = pd.Series(C["^VIX"]).ffill().values
        ch = np.full(len(vc), np.nan)
        ch[1:] = (vc[1:] - vc[:-1]) / vc[:-1] * 1e4
        vix_ch[1:] = ch[:-1]
        for tn, g in tg.items():
            for cn, m in cal.items():
                x = g.copy()
                x[~m] = np.nan
                add(f"eq[{nm}] {tn} 暦={cn}", x)
            # 夜間は前日の引けで建てるので、前日の値は未確定(米株は引けの後)。1日余分に遅らせて未来を使わない
            lag = 1 if tn.startswith("夜間") else 0
            op = np.concatenate([np.full(lag, np.nan), own_prev[: len(own_prev) - lag]])
            vx = np.concatenate([np.full(lag, np.nan), vix_ch[: len(vix_ch) - lag]])
            add(f"eq[{nm}] {tn} 前日の自分の動きに追随" + ("(1日遅れ)" if lag else ""), np.sign(op) * g, np.abs(op))
            add(f"eq[{nm}] {tn} 前日のVIX変化に追随" + ("(1日遅れ)" if lag else ""), np.sign(vx) * g, np.abs(vx))
        gap = (o - pc) / pc * 1e4
        add(f"eq[{nm}] 日中 寄りのギャップに追随", np.sign(gap) * tg["日中(寄→引)"], np.abs(gap))
        if not us:
            usr = np.full(len(days), np.nan)
            usr[1:] = ((C["^GSPC"] - prevc["^GSPC"]) / prevc["^GSPC"] * 1e4)[:-1]
            add("eq[日経] 日中 米株の前夜の動きに追随", np.sign(usr) * tg["日中(寄→引)"], np.abs(usr))
            add("eq[日経] 日中 米株の前夜と寄りのギャップが同向の時に追随", np.where(np.sign(usr) == np.sign(gap), np.sign(usr) * tg["日中(寄→引)"], np.nan), np.abs(usr))
        else:
            jp = ((C["^N225"] - prevc["^N225"]) / prevc["^N225"] * 1e4)
            add(f"eq[{nm}] 日中 同日の日経の動きに追随", np.sign(jp) * tg["日中(寄→引)"], np.abs(jp))
    return dict(days=days, G=np.stack(cols, 1), specs=specs, cost=EQ_COST, S=np.stack(scol, 1),
                dev_end=19724 if etf else DEV_END, wf_start=19358 if etf else WF_START)


FAMS = {
    "tod": fam_tod, "cal": fam_cal, "event": fam_event, "daily": fam_daily, "jpyfactor": fam_jpyfactor,
    "volcomp": fam_volcomp, "shock": fam_shock, "equity": fam_equity, "equity_us": lambda d=1: fam_equity(d, "us"), "equity_jp": lambda d=1: fam_equity(d, "jp"),
}


# ---------------------------------------------------------------- 統計
# {"責務": {"nz_inv": "標準正規の上側確率pに対する値(二分法)"}, "戻り値": {"z": "z"}}
def nz_inv(p):
    lo, hi = 0.0, 40.0
    for _ in range(100):
        m = (lo + hi) / 2
        if 0.5 * math.erfc(m / math.sqrt(2)) > p:
            lo = m
        else:
            hi = m
    return (lo + hi) / 2


# {"責務": {"wilson_lo": "勝率のWilson下限"}, "戻り値": {"lo": "95%区間の下限"}}
def wilson_lo(k, n):
    if n == 0:
        return float("nan")
    z, p = 1.96, k / n
    return (p + z * z / (2 * n) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)


# {"責務": {"stats": "有効な日の純損益から、本数・平均・t・日シャープ・日勝率・最悪の日を出す"}, "引数": {"net": "日損益(NaNは取引なし)"}, "戻り値": {"s": "辞書"}}
def stats(net):
    x = net[np.isfinite(net)]
    n = len(x)
    if n < 5:
        return dict(n=n, mean=float("nan"), t=float("nan"), sharpe=float("nan"), win=float("nan"), win_lo=float("nan"), worst=float("nan"))
    sd = x.std(ddof=1)
    k = int((x > 0).sum())
    return dict(n=n, mean=float(x.mean()), t=float(x.mean() / sd * math.sqrt(n)) if sd > 0 else 0.0, sharpe=float(x.mean() / sd) if sd > 0 else 0.0,
                win=k / n, win_lo=wilson_lo(k, n), worst=float(x.min()))


# {"責務": {"col_tstats": "全仕様の、符号を開発の平均の向きに合わせた費用後のt値と符号を出す"}, "引数": {"G": "日×仕様", "mask": "使う日", "cost": "費用", "nmin": "最低の稼働日数"}, "戻り値": {"t": "t値", "sgn": "符号"}}
def col_tstats(G, mask, cost, nmin=30):
    g = np.where(mask[:, None], G, np.nan)
    ok = np.isfinite(g)
    n = ok.sum(0)
    m = np.nanmean(g, 0)
    sd = np.nanstd(g, 0, ddof=1)
    sgn = np.where(m >= 0, 1.0, -1.0)
    net_m = sgn * m - cost
    t = np.where((n >= nmin) & (sd > 0), net_m / sd * np.sqrt(n), -np.inf)
    return t, sgn


# {"責務": {"walk_forward": "四半期ごとに、それまでの日だけで最良の仕様と符号を選び、次の四半期を取引する"}, "戻り値": {"net": "日ごとの純損益(NaNは取引なし)", "picks": "選んだ仕様の番号の列"}}
def walk_forward(days, G, cost, wf_start=WF_START):
    net = np.full(len(days), np.nan)
    picks = []
    q0 = jst_date(days).to_period("Q")
    qs = pd.Series(np.arange(len(days)), index=q0)
    for q, grp in qs.groupby(level=0):
        first = days[grp.values[0]]
        if first < wf_start:
            continue
        t, sgn = col_tstats(G, days < first, cost, nmin=40)
        if not np.isfinite(t).any() or t.max() <= 0:
            picks.append(-1)
            continue
        k = int(np.argmax(t))
        picks.append(k)
        rows = grp.values
        net[rows] = sgn[k] * G[rows, k] - cost
    return net, picks


# {"責務": {"by_year": "年ごとの本数・平均・勝率"}, "戻り値": {"rows": "年→辞書"}}
def by_year(days, net):
    yr = jst_date(days).year.values
    out = {}
    for y in np.unique(yr):
        s = stats(net[yr == y])
        if s["n"] >= 5:
            out[int(y)] = (s["n"], round(s["mean"], 2), round(s["win"], 3))
    return out


# {"責務": {"conf_table": "信号の強さの順で、上位の割合ごとの正解率(向きの的中)と費用後の平均"}, "戻り値": {"rows": "割合→(件数,正解率,費用後平均)"}}
def conf_table(g, s, sgn, cost):
    ok = np.isfinite(g) & np.isfinite(s) if s is not None else np.zeros(len(g), bool)
    if ok.sum() < 50:
        return None
    gg, ss = sgn * g[ok], s[ok]
    out = {}
    for cov in (1.0, 0.5, 0.2, 0.1):
        thr = np.quantile(ss, 1 - cov) if cov < 1 else -np.inf
        m = ss >= thr
        out[cov] = (int(m.sum()), round(float((gg[m] > cost).mean()), 3), round(float(gg[m].mean() - cost), 2))
    return out


# {"責務": {"calib_deciles": "信号の強さの5分位ごとの、向きの的中率(較正の代わり)"}, "戻り値": {"v": "5分位の的中率"}}
def calib(g, s, sgn):
    ok = np.isfinite(g) & np.isfinite(s) if s is not None else np.zeros(len(g), bool)
    if ok.sum() < 100:
        return None
    gg, ss = sgn * g[ok], s[ok]
    q = np.quantile(ss, [0.2, 0.4, 0.6, 0.8])
    b = np.searchsorted(q, ss)
    return [round(float((gg[b == i] > 0).mean()), 3) for i in range(5)]


# {"責務": {"describe": "選んだ仕様の詳細(年別・前後半・信号の強さ別・約定遅れ・費用1.5倍)を出す"}, "戻り値": {"d": "辞書"}}
def describe(fname, fam, k, sgn, delay_fams):
    days, G, cost = fam["days"], fam["G"], fam["cost"]
    net = sgn * G[:, k] - cost
    act = np.isfinite(net)
    half = np.where(act)[0]
    mid = len(half) // 2
    s1, s2 = stats(net[half[:mid]]), stats(net[half[mid:]])
    acc = float(((sgn * G[:, k])[act] > 0).mean())
    d = dict(spec=fam["specs"][k], sign=int(sgn), accuracy_gross=round(acc, 3), years=by_year(days, net),
             half1=(round(s1["mean"], 2), round(s1["t"], 2)), half2=(round(s2["mean"], 2), round(s2["t"], 2)),
             cost15=round(float((sgn * G[:, k])[act].mean() - cost * 1.5), 2),
             conf=conf_table(G[:, k], None if fam["S"] is None else fam["S"][:, k], sgn, cost),
             calib=calib(G[:, k], None if fam["S"] is None else fam["S"][:, k], sgn))
    dl = {}
    if fname in delay_fams:
        for dly in DELAYS:
            f2 = delay_fams[fname](dly)
            n2 = sgn * f2["G"][:, k] - cost
            test = n2[days >= DEV_END]
            s = stats(test)
            dl[dly] = (s["n"], round(s["mean"], 2), round(s["t"], 2))
    d["delay_test(n,mean,t)"] = dl
    return d


# {"責務": {"to_stream": "日ごとの純損益から流れ(Stream)を作る(取引のあった日だけ)"}, "戻り値": {"s": "Stream"}}
def to_stream(name, group, days, net):
    ok = np.isfinite(net)
    return Stream(name, group, days[ok].astype(np.int64), net[ok], np.ones(int(ok.sum()), dtype=np.int64))


# {"責務": {"main": "全家族を回し、開発で選ぶ・全期間で選ぶ・歩進の3通りの成績と、補正後の有意性を出す"}}
def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    fx_delay = {k: v for k, v in FAMS.items() if k in ("tod", "cal", "event", "daily", "jpyfactor", "volcomp", "shock")}
    fams = {}
    for name, fn in FAMS.items():
        fams[name] = fn(1)
        print(name, fams[name]["G"].shape, flush=True)
    N = sum(len(f["specs"]) for f in fams.values())
    nfam = len(fams)
    zN = nz_inv(0.025 / N)
    print(f"試した仕様の数 N={N}  Bonferroni(両側5%)のz={zN:.2f}", flush=True)
    report = dict(N=N, zN=zN, families={})
    streams_all, streams_sel = [], []
    for fname, fam in fams.items():
        days, G, cost = fam["days"], fam["G"], fam["cost"]
        dev_end = fam.get("dev_end", DEV_END)
        dev = days < dev_end
        t, sg = col_tstats(G, dev, cost)
        kd = int(np.argmax(t))
        tf, sf = col_tstats(G, np.ones(len(days), bool), cost)
        kf = int(np.argmax(tf))
        net_d = sg[kd] * G[:, kd] - cost
        net_f = sf[kf] * G[:, kf] - cost
        net_w, picks = walk_forward(days, G, cost, fam.get("wf_start", WF_START))
        r = dict(K=len(fam["specs"]),
                 dev_pick=dict(spec=fam["specs"][kd], dev=stats(np.where(dev, net_d, np.nan)), test=stats(np.where(~dev, net_d, np.nan)), dev_end=int(dev_end),
                               dev_t=float(t[kd]), dev_sig_after_bonf=bool(t[kd] > zN)),
                 full_pick=dict(spec=fam["specs"][kf], all=stats(net_f), t=float(tf[kf]), sig_after_bonf=bool(tf[kf] > zN)),
                 walk_forward=stats(net_w), wf_pick_changes=int(len(set(picks))),
                 wf_spec_most=fam["specs"][max(set(picks), key=picks.count)] if picks and max(picks) >= 0 else None)
        te = r["dev_pick"]["test"]
        r["dev_pick"]["test_p_adj"] = float(min(1.0, 0.5 * math.erfc(te["t"] / math.sqrt(2)) * nfam)) if np.isfinite(te["t"]) else None
        r["dev_pick"]["detail"] = describe(fname, fam, kd, sg[kd], fx_delay)
        if kf != kd:
            r["full_pick"]["detail"] = describe(fname, fam, kf, sf[kf], fx_delay)
        report["families"][fname] = r
        grp = f"edge:{fname}"
        streams_all += [to_stream(f"edge:{fname}:dev", grp, days, net_d), to_stream(f"edge:{fname}:full", grp, days, net_f),
                        to_stream(f"edge:{fname}:wf", grp, days, net_w)]
        print(fname, "dev", fam["specs"][kd], "dev_t", round(t[kd], 2), "test", {k: round(v, 3) for k, v in te.items()},
              "| WF", {k: round(v, 3) for k, v in r["walk_forward"].items()}, flush=True)
    # 上位の仕様(全期間のt)を家族をまたいで並べる(参考)
    allrows = []
    for fname, fam in fams.items():
        tf, sf = col_tstats(fam["G"], np.ones(len(fam["days"]), bool), fam["cost"])
        for k in np.argsort(-tf)[:3]:
            if np.isfinite(tf[k]):
                allrows.append((float(tf[k]), fname, fam["specs"][int(k)], int(sf[k])))
    report["top_full_specs"] = sorted(allrows, reverse=True)[:15]
    # 歩進が正で、開発→検証も正の流れを「選別」とする
    for s in streams_all:
        fam_name = s.name.split(":")[1]
        kind = s.name.split(":")[2]
        stt = stats(s.pnl_bp)
        report.setdefault("stream_stats", {})[s.name] = stt
        if kind == "wf" and stt["mean"] > 0 and stt["t"] > 2:
            streams_sel.append(s)
    save_streams(streams_all, out / "edge_streams_all.csv")
    save_streams(streams_sel, out / "edge_streams_sel.csv")
    (out / "edge_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("選別した歩進の流れ:", [s.name for s in streams_sel])


if __name__ == "__main__":
    main()
