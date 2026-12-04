# ruff: noqa: E501
# {
#   "責務": {"rel_measure": "関係のカタログの上位から、実データで測る。信号(先行側)→結果(遅れる側)の日損益を、費用後・前半後半・直近窓・補正後有意性・遅れ耐性つきで出し、流れCSVに保存する"},
#   "補足": [
#     "使い方: PYTHONPATH=src nice -n 10 python3 scripts/research/rel_measure.py",
#     "入力: data/yahoo_aux.sqlite3(日足)、data/relcat/*.csv(rel_fetch.py と rel_fx_extract.py の出力)",
#     "向きは H(事前に決めた仮説の向き)と WF(その日より前だけで決める逐次の向き)の両方を出す",
#     "試した数Kは、関係×費用の設定の数。補正後p=max(t検定p, 循環シフトp)×K",
#     "出力: data/relcat/results.json、data/relcat/streams_rel.csv(Hの向きで平均が正の流れ)"
#   ]
# }
import json
import sqlite3
from pathlib import Path

import numpy as np

from fx_trader.integration.streams import save_streams, trading_day
from fx_trader.sources.public_candles import load_candles
from fx_trader.strategies.relationship_scan import (
    asof_values,
    evaluate,
    to_stream,
    walk_forward_direction,
)

DAY = 86_400_000
H = 3_600_000
OUT = Path("data/relcat")


# {
#   "責務": {"yahoo": "日足(始値・終値)を、日付の整数(1970-01-01=0)とともに返す"},
#   "引数": {"sym": "Yahooの記号"}, "戻り値": {"d": "日付の整数", "o": "始値", "c": "終値"}
# }
def yahoo(sym):
    c = sqlite3.connect("file:data/yahoo_aux.sqlite3?mode=ro", uri=True)
    r = c.execute(
        "select start_ms,open,close from bars where source='yahoo_1d' and symbol=? order by start_ms",
        (sym,),
    ).fetchall()
    a = np.array([(x[0] // DAY, float(x[1]), float(x[2])) for x in r])
    return a[:, 0].astype(np.int64), a[:, 1], a[:, 2]


# {
#   "責務": {"bn": "Binanceの1時間足CSVを(開始ms, 始値, 終値)で返す"},
#   "引数": {"sym": "銘柄", "kind": "bn または hl"}, "戻り値": {"t": "開始ms", "o": "始値", "c": "終値"}
# }
def hourly(sym, kind="bn"):
    c = load_candles(OUT / f"{kind}_{sym.replace(':', '_')}_1h.csv")
    a = np.array(c)
    return a[:, 0].astype(np.int64), a[:, 1], a[:, 4]


# {
#   "責務": {"fx_mid": "FX抽出CSVから、時刻→仲値の辞書を返す"},
#   "引数": {"sym": "ペア"}, "戻り値": {"d": "{t_ms: mid}"}
# }
def fx_mid(sym):
    d = {}
    for line in (OUT / f"fx_{sym}.csv").read_text().splitlines()[1:]:
        t, b, a = line.split(",")
        d[int(t)] = (float(b) + float(a)) / 2
    return d


def bp(a, b):
    return (np.asarray(b) / np.asarray(a) - 1) * 1e4


TESTS = []  # (名前, 群, 日の番号, 信号, 結果bp, 費用bp, 仮説の向き, 遅れ後の結果bpまたはNone, 備考)


# {
#   "責務": {"add": "測定の1件を登録する"},
#   "引数": {"name": "名前", "grp": "仲間", "days": "日の番号(足ごとなら足の日)", "sig": "信号", "ret": "結果(bp)", "cost": "費用(bp)", "hyp": "仮説の向き", "ret_delay": "遅れた時の結果", "thr": "信号の閾値", "intraday": "足単位か"}
# }
def add(name, grp, days, sig, ret, cost, hyp, ret_delay=None, thr=0.0, intraday=False, note=""):
    TESTS.append(
        dict(
            name=name,
            grp=grp,
            days=np.asarray(days),
            sig=np.asarray(sig, float),
            ret=np.asarray(ret, float),
            cost=cost,
            hyp=hyp,
            ret_delay=ret_delay,
            thr=thr,
            intraday=intraday,
            note=note,
        )
    )


# {
#   "責務": {"us_to_jp": "米国の前営業日の動き→日本の同日の寄り→引け(寄付で入り引けで出る)を登録する"},
#   "引数": {"name": "名前", "us": "米国側の記号", "jp": "日本側の記号", "cost": "費用", "hyp": "向き", "field": "ret(価格の動き)かdiff(差分)"}
# }
def us_to_jp(name, us, jp, cost, hyp=1.0, diff=False):
    ud, uo, uc = yahoo(us)
    jd, jo, jc = yahoo(jp)
    sig = np.diff(uc) if diff else bp(uc[:-1], uc[1:])
    sd = ud[1:]
    s = asof_values(sd, sig, jd - 1)
    add(name, "米→日", jd, s, bp(jo, jc), cost, hyp, note="日足のため遅れ耐性は測れない")


# {
#   "責務": {"us_to_fx": "米国の動き(前営業日の引け、UTC22時より前)→FXの翌日22時までの動きを登録する"},
#   "引数": {"name": "名前", "us": "米国側の記号", "fx": "ペア", "cost": "費用", "hyp": "向き", "diff": "差分か"}
# }
def us_to_fx(name, us, fx, cost, hyp=1.0, diff=False):
    ud, uo, uc = yahoo(us)
    m = fx_mid(fx)
    ts = np.array(sorted(t for t in m if t % DAY == 22 * H))
    px = np.array([m[t] for t in ts])
    dates = ts // DAY
    sig_s = np.diff(uc) if diff else bp(uc[:-1], uc[1:])
    s = asof_values(ud[1:], sig_s, dates[:-1])
    ok = np.isin(dates[:-1], ud[1:])  # 米国が開いていた日だけ(同じ日付の信号)
    s = np.where(ok, s, np.nan)
    add(
        name,
        "米→為替",
        dates[:-1] + 1,
        s,
        bp(px[:-1], px[1:]),
        cost,
        hyp,
        note="日足のため遅れ耐性は測れない",
    )


# {
#   "責務": {"build": "全測定を登録する"}, "副作用": ["データを読む"]
# }
def build():
    us_to_jp("R01 SPY→1321.T(日経ETF) 寄→引", "SPY", "1321.T", 4.0)
    us_to_jp("R02 QQQ→6758.T(ソニー) 寄→引", "QQQ", "6758.T", 8.0)
    us_to_jp("R03 NVDA→9984.T(ソフトバンクG) 寄→引", "NVDA", "9984.T", 8.0)
    us_to_jp("R04 VIX変化→1321.T 寄→引", "^VIX", "1321.T", 4.0, hyp=-1.0)
    us_to_jp("R05 SPY→7203.T(トヨタ) 寄→引", "SPY", "7203.T", 8.0)
    # 日本→米国: 日経の引け→米国の寄り→引け
    jd, jo, jc = yahoo("^N225")
    sd, so, sc = yahoo("SPY")
    sig = asof_values(jd[1:], bp(jc[:-1], jc[1:]), sd)
    add(
        "R06 日経平均→SPY(同日の米国 寄→引)",
        "日→米",
        sd,
        sig,
        bp(so, sc),
        2.0,
        1.0,
        note="日足のため遅れ耐性は測れない",
    )
    us_to_fx("R07 米10年金利変化→USD/JPY(翌日)", "^TNX", "USD_JPY", 1.5, 1.0, diff=True)
    us_to_fx("R08 WTI原油→CAD/JPY(翌日)", "CL=F", "CAD_JPY", 3.0, 1.0)
    us_to_fx("R09 金先物→AUD/JPY(翌日)", "GC=F", "AUD_JPY", 3.0, 1.0)
    us_to_fx("R10 S&P500→USD/JPY(翌日)", "^GSPC", "USD_JPY", 1.5, 1.0)
    us_to_fx("R11 VIX変化→AUD/JPY(翌日)", "^VIX", "AUD_JPY", 3.0, -1.0, diff=True)
    # 仲値(五十日)
    m = fx_mid("USD_JPY")
    dts, sg, rt, wk = [], [], [], []
    for J in range(int(min(m) // DAY) + 1, int(max(m) // DAY) + 1):
        a, b = (J - 1) * DAY + 86_100_000, J * DAY + 3_300_000
        if a in m and b in m:
            dts.append(J)
            wk.append(((J + 3) % 7) < 5)  # 1970-01-01は木曜。0=木...
            rt.append(bp(m[a], m[b]))
            sg.append(0)
    dts = np.array(dts)
    import datetime as dt

    dom = np.array([(dt.date(1970, 1, 1) + dt.timedelta(days=int(J))).day for J in dts])
    goto = np.isin(dom, [5, 10, 15, 20, 25, 30])
    add(
        "R12 仲値(日本時間8:55→9:55) 五十日のUSD/JPY買い",
        "時間帯",
        dts,
        np.where(goto, 1.0, np.nan),
        rt,
        1.5,
        1.0,
        note="1分足が無い時刻は除外。遅れ耐性は測れない",
    )
    add(
        "R13 (対照)仲値 五十日以外のUSD/JPY買い",
        "時間帯",
        dts,
        np.where(~goto, 1.0, np.nan),
        rt,
        1.5,
        1.0,
        note="対照",
    )
    # 資金調達率の精算の前後(BTC現物1時間足で代用)
    t, o, c = hourly("BTCUSDT")
    ret = bp(o, c)
    ret_next = np.concatenate([ret[1:], [np.nan]])
    for h in (23, 0, 7, 8, 15, 16):
        sel = ((t // H) % 24) == h
        add(
            f"R14 BTC 精算{'前' if h in (23, 7, 15) else '後'}の1時間 UTC{h}時台(向きは逐次)",
            "構造的な流れ",
            trading_day(t[sel]),
            np.ones(sel.sum()),
            ret[sel],
            3.0,
            0.0,
            ret_delay=ret_next[sel],
            intraday=False,
            note="向きはHなし(逐次のみ)",
        )
    # ステーブル・ラップドの乖離
    for sym, thr, cost in (
        ("USDCUSDT", 3.0, 2.0),
        ("USDCUSDT", 3.0, 10.0),
        ("FDUSDUSDT", 2.0, 2.0),
        ("WBTCBTC", 10.0, 10.0),
        ("WBTCBTC", 10.0, 2.0),
    ):
        t, o, c = hourly(sym)
        ref = 1.0
        dev = (c - ref) * 1e4
        nxt = bp(c[:-1], c[1:])
        ok = np.diff(t) == H
        sig = np.where(ok, -dev[:-1], np.nan)
        r2 = np.concatenate([bp(c[1:-1], c[2:]), [np.nan]]) if len(c) > 2 else None
        add(
            f"R15 {sym}の1からの乖離→次の1時間(費用{cost:g}bp)",
            "ペグ",
            trading_day(t[:-1]),
            sig,
            np.where(ok, nxt, np.nan),
            cost,
            1.0,
            ret_delay=np.where(ok, r2, np.nan),
            thr=thr,
            intraday=True,
            note="1時間ごとに売買",
        )
    # 三角裁定
    tb, ob, cb = hourly("BTCUSDT")
    te, oe, ce = hourly("ETHUSDT")
    tr, orr, cr = hourly("ETHBTC")
    common, ib, ie = np.intersect1d(tb, te, return_indices=True)
    common, ib2, ir = np.intersect1d(common, tr, return_indices=True)
    cbb, cee, crr = cb[ib][ib2], ce[ie][ib2], cr[ir]
    dev = (crr / (cee / cbb) - 1) * 1e4
    nxt = bp(crr[:-1], crr[1:])
    ok = np.diff(common) == H
    add(
        "R16 ETHBTCの三角(ETHUSDT/BTCUSDT)からの乖離→次の1時間",
        "同じ原資産の別の場",
        trading_day(common[:-1]),
        np.where(ok, -dev[:-1], np.nan),
        np.where(ok, nxt, np.nan),
        10.0,
        1.0,
        thr=1.0,
        intraday=True,
        note="3脚で費用10bpは楽観",
    )
    # 円建て(Binance BTCJPY)と USDT×ドル円の乖離
    tj, oj, cj = hourly("BTCJPY")
    mm = fx_mid("USD_JPY")
    ts22 = np.array(sorted(x for x in mm if x % DAY == 22 * H))
    fxp = np.array([mm[x] for x in ts22])
    hj = dict(zip(tj, cj, strict=False))
    hb = dict(zip(tb, cb, strict=False))
    dd, prem, rj = [], [], []
    for k in range(len(ts22) - 1):
        a, b = (
            ts22[k] // H * H - H,
            ts22[k + 1] // H * H - H,
        )  # 22時の1時間前から始まる足の終値=22時の値
        if all(x in hj and x in hb for x in (a, b)) and ts22[k + 1] - ts22[k] <= 4 * DAY:
            p0 = hj[a] / (hb[a] * fxp[k]) - 1
            dd.append(ts22[k] // DAY + 1)
            prem.append(p0 * 1e4)
            rj.append(bp(hj[a], hj[b]) - bp(hb[a] * fxp[k], hb[b] * fxp[k + 1]))
    prem = np.array(prem)
    z = (prem - np.median(prem)) / (
        1.4826 * np.median(np.abs(prem - np.median(prem))) + 1e-9
    )  # 外れ値に強い尺度
    add(
        "R17 BTC円建て(Binance BTCJPY)の乖離→翌日の円建て対USDT×ドル円",
        "同じ原資産の別の場",
        dd,
        -z,
        rj,
        8.0,
        1.0,
        thr=1.5,
        note="乖離=円建て÷(USDT建て×USD/JPY)。2脚+為替で費用8bp。日足のため遅れ耐性は測れない",
    )
    # ETFと指数の乖離
    d1, o1, c1 = yahoo("1321.T")
    dn, on, cn = yahoo("^N225")
    cm, i1, i2 = np.intersect1d(d1, dn, return_indices=True)
    r1, rn = bp(c1[i1][:-1], c1[i1][1:]), bp(cn[i2][:-1], cn[i2][1:])
    lr = np.log(c1[i1] / cn[i2])
    zz = lr[:-1] - np.convolve(lr, np.ones(60) / 60, "same")[:-1]
    diff = r1 - rn
    bad = np.abs(diff) > 1000  # 分割などのデータの食い違いは除く
    add(
        "R18 1321.T対^N225の比の乖離→翌日の差(ETF買い・指数売り)",
        "ETF/NAV",
        cm[1:],
        np.where(bad, np.nan, np.concatenate([[np.nan], -np.sign(np.diff(lr))[:-1]])),
        np.where(bad, np.nan, diff),
        5.0,
        1.0,
        note=f"同時刻の終値同士。食い違い{int(bad.sum())}日を除外",
    )
    # VIX→BTC
    vd, vo, vc = yahoo("^VIX")
    t, o, c = hourly("BTCUSDT")
    t22 = t[((t // H) % 24) == 21]
    p22 = c[((t // H) % 24) == 21]  # 21時台の足の終値=22時の価格
    dts = t22 // DAY
    s = asof_values(vd[1:], np.diff(vc), dts[:-1])
    ok = np.isin(dts[:-1], vd[1:])
    add(
        "R19 VIX変化→BTC(UTC22時から翌22時)",
        "情報の順",
        dts[:-1] + 1,
        np.where(ok, s, np.nan),
        bp(p22[:-1], p22[1:]),
        3.0,
        -1.0,
        note="日足のため遅れ耐性は測れない",
    )
    # 週末: PAXG→金先物の月曜の寄り→引け(取引できる側)
    gd, go, gc = yahoo("GC=F")
    tp, op, cp = hourly("PAXGUSDT")
    px = dict(zip(tp, cp, strict=False))
    pxo = dict(zip(tp, op, strict=False))
    ds, sg, gap, oc = [], [], [], []
    for k, d in enumerate(gd):
        if (d + 3) % 7 != 4:  # 月曜(1970-01-01は木曜: d%7==0が木。月曜は d%7==4)
            continue
        fri = (d - 3) * DAY + 21 * H  # 金曜21時台の足(終値=22時)
        sun = (d - 1) * DAY + 21 * H  # 日曜21時の始値
        if fri in px and sun in pxo and k > 0:
            ds.append(d)
            sg.append(bp(px[fri], pxo[sun]))
            gap.append(bp(gc[k - 1], go[k]))
            oc.append(bp(go[k], gc[k]))
    ds, sg, gap, oc = map(np.array, (ds, sg, gap, oc))
    add(
        "R20 PAXGの週末の動き→金先物の月曜 寄→引",
        "時間帯の差",
        ds,
        sg,
        oc,
        3.0,
        1.0,
        note="週末のPAXG(金22時→日21時)。標本は週ごと",
    )
    add(
        "R20g PAXGの週末の動き→金先物の月曜の窓(参考:取引できない)",
        "時間帯の差",
        ds,
        sg,
        gap,
        0.0,
        1.0,
        note="窓(金曜引け→月曜寄り)は取れる価格が無い。相関と的中率だけ見る",
    )
    # 週末: BTC→SPY月曜の窓・寄り→引け
    tb, ob, cb = hourly("BTCUSDT")
    bx = dict(zip(tb, cb, strict=False))
    bxo = dict(zip(tb, ob, strict=False))
    ds, sg, gap, oc = [], [], [], []
    for k, d in enumerate(sd):
        if (d + 3) % 7 != 4 or k == 0:
            continue
        fri = (d - 3) * DAY + 21 * H
        mon = d * DAY + 13 * H  # 月曜13時UTC(米株の寄りの前)の始値
        if fri in bx and mon in bxo:
            ds.append(d)
            sg.append(bp(bx[fri], bxo[mon]))
            gap.append(bp(sc[k - 1], so[k]))
            oc.append(bp(so[k], sc[k]))
    ds, sg, gap, oc = map(np.array, (ds, sg, gap, oc))
    add(
        "R21 BTCの週末の動き(金22時→月13時UTC)→SPYの月曜 寄→引",
        "時間帯の差",
        ds,
        sg,
        oc,
        2.0,
        1.0,
        note="標本は週ごと",
    )
    add(
        "R21g BTCの週末の動き→SPYの月曜の窓(参考:取引できない)",
        "時間帯の差",
        ds,
        sg,
        gap,
        0.0,
        1.0,
        note="窓は取れる価格が無い",
    )
    # Hyperliquid JP225 → 日経の寄り→引け(夜間の動き)
    th, oh, ch = hourly("xyz:JP225", "hl")
    hc = dict(zip(th, ch, strict=False))
    ho = dict(zip(th, oh, strict=False))
    jd, jo, jc = yahoo("^N225")
    ds, sg, gap, oc = [], [], [], []
    for k in range(1, len(jd)):
        J, P = jd[k], jd[k - 1]
        a = P * DAY + 6 * H  # 前営業日15時JST=6時UTC。この時刻の足の始値
        b = J * DAY  # 当日0時UTC(9時JST)の足の始値
        if a in ho and b in ho and (th[0] <= a):
            ds.append(J)
            sg.append(bp(ho[a], ho[b]))
            gap.append(bp(jc[k - 1], jo[k]))
            oc.append(bp(jo[k], jc[k]))
    ds, sg, gap, oc = map(np.array, (ds, sg, gap, oc))
    sg_early = []  # 窓の1時間前までの動き(開く直前の動きを除く)
    for J in ds:
        k = int(np.where(jd == J)[0][0])
        a, b = jd[k - 1] * DAY + 6 * H, J * DAY - H
        sg_early.append(bp(ho[a], ho[b]) if (a in ho and b in ho) else np.nan)
    add(
        "R22d 同、信号を開く1時間前までの動きにした遅れ版",
        "時間帯の差",
        ds,
        sg_early,
        oc,
        6.0,
        1.0,
        note="信号が1時間早く確定した版",
    )
    add(
        "R22p 同、前日の夜間の動きを使う対照(関係が無いはず)",
        "時間帯の差",
        ds[1:],
        sg[:-1],
        oc[1:],
        6.0,
        1.0,
        note="対照",
    )
    # 取引できる側: 日経225ETF(1321.T)の寄り→引け(指数の寄りは構成銘柄の初値の寄せ集めで古い値を含むため、ETFの実際の寄り値で測る)
    ed, eo, ec = yahoo("1321.T")
    ek = {int(d): i for i, d in enumerate(ed)}
    keep = np.array([int(J) in ek for J in ds])
    e_oc = np.array([bp(eo[ek[int(J)]], ec[ek[int(J)]]) if int(J) in ek else np.nan for J in ds])
    add(
        "R22e 同、取引できるETF(1321.T)の寄り→引け",
        "時間帯の差",
        ds[keep],
        sg[keep],
        e_oc[keep],
        4.0,
        1.0,
        note="ETFの実際の寄り値で入る",
    )
    add(
        "R22 Hyperliquid JP225の夜間の動き→日経平均の寄り→引け",
        "時間帯の差",
        ds,
        sg,
        oc,
        6.0,
        1.0,
        note="HLは直近約7か月のみ",
    )
    add(
        "R22g Hyperliquid JP225の夜間の動き→日経平均の窓(参考)",
        "時間帯の差",
        ds,
        sg,
        gap,
        0.0,
        1.0,
        note="窓は取れる価格が無い",
    )


# {
#   "責務": {"main": "全測定を走らせ、表を出し、流れCSVとJSONを保存する"}, "戻り値": {"code": "0"}, "副作用": ["ファイルを書く", "表示"]
# }
def main() -> int:
    build()
    k = len([t for t in TESTS if not t["name"].split()[0].endswith("g")])
    rows, streams = [], []
    for T in TESTS:
        sig, ret = T["sig"], T["ret"]
        days = T["days"] if T["intraday"] else None
        res = {}
        for tag in ("H", "WF"):
            if tag == "H":
                if T["hyp"] == 0.0:
                    continue
                d = T["hyp"]
            else:
                d = walk_forward_direction(sig, ret, 40 if not T["intraday"] else 300)
            rep, pnl, act, ud = evaluate(T["name"], sig, ret, T["cost"], d, T["thr"], k, days=days)
            res[tag] = (rep, pnl, act, ud)
        rep0 = (res.get("H") or res["WF"])[0]
        delay = None
        if T["ret_delay"] is not None and "H" in res or (T["ret_delay"] is not None):
            d = T["hyp"] if T["hyp"] != 0.0 else walk_forward_direction(sig, ret, 300)
            r2, *_ = evaluate(T["name"], sig, T["ret_delay"], T["cost"], d, T["thr"], k, days=days)
            delay = r2.mean_bp
        row = {
            "name": T["name"],
            "grp": T["grp"],
            "cost": T["cost"],
            "note": T["note"],
            "delay_mean": delay,
        }
        for tag, (rep, pnl, act, ud) in res.items():
            row[tag] = {
                k2: (v if not isinstance(v, dict) else {str(a): b for a, b in v.items()})
                for k2, v in rep.__dict__.items()
            }
        rows.append(row)
        if "H" in res and not T["name"].split()[0].endswith("g"):
            rep, pnl, act, ud = res["H"]
            dd = ud if ud is not None else (T["days"] if len(T["days"]) == len(pnl) else None)
            if dd is not None and rep.mean_bp > 0 and rep.n >= 30:
                nm = T["name"].split()[0] + "_" + T["name"].split()[1][:12]
                streams.append(to_stream(nm, "rel_" + T["grp"], dd, pnl, act))
        wf = res["WF"][0]
        r365 = rep0.recent.get("365") or rep0.recent.get(365)
        r365s = f"{r365[0]:+.1f}/{r365[1] * 100:.0f}%" if r365 else "-"
        print(
            f"WF: n={wf.n} mean={wf.mean_bp:+.2f} win={wf.win * 100:.1f}% sh={wf.sharpe:+.2f} h1/h2={wf.half1:+.1f}/{wf.half2:+.1f} p={wf.p_bonf:.3f} | r365={r365s} delay={delay}"
        )
        print(
            f"{T['name'][:60]:60s} n={rep0.n:5d} mean={rep0.mean_bp:+6.2f} gross={rep0.gross_bp:+6.2f} win={rep0.win * 100:4.1f}% sh={rep0.sharpe:+5.2f} h1/h2={rep0.half1:+5.1f}/{rep0.half2:+5.1f} corr={rep0.corr:+.3f} hit={rep0.hit * 100:4.1f}% p={rep0.p_bonf:.3f}",
            flush=True,
        )
    (OUT / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1, default=float))
    if streams:
        save_streams(streams, OUT / "streams_rel.csv")
    print("K=", k, "streams", len(streams))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
