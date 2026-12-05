# ruff: noqa: E501
# {
#   "責務": {"method_flows_run": "未流れ化の手法を、未来を使わない毎時格子の日損益の流れにして results/streams/<群>.csv.gz に保存する"},
#   "補足": ["使い方: python scripts/research/method_flows_run.py 作業フォルダ 群名(tech|season|rel|grp|pred|gap|macro|minll) [--db --aux-db --end-day --out]", "格子は fx_trader.integration.method_flows 参照。出力は既定で2024-01-01〜2025-12-01の取引日"]
# }
import argparse
import gzip
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.integration.method_flows import (
    HOUR_MS,
    bucket_forecast,
    cost_rt,
    forward_ret_bp,
    hourly_to_stream,
    hysteresis_position,
    load_hourly,
    position_pnl,
    ridge_walk_forward,
    tech_positions,
    trailing_top_mask,
)
from fx_trader.integration.streams import Stream, trading_day

DB = "/home/user/fx-trader/data/fx_trader.sqlite3"
AUX_DB = "/home/user/fx-trader/data/yahoo_aux.sqlite3"
START_DAY, END_DAY = 19723, 20423  # 2024-01-01 .. 2025-12-01
FX = ["USD_JPY", "EUR_JPY", "GBP_JPY", "AUD_JPY", "NZD_JPY", "CAD_JPY"]
CR = {"BTC": "BTC_JPY", "ETH": "ETH_JPY", "XRP": "XRP", "SOL": "SOL", "DOGE": "DOGE", "LTC": "LTC"}
SINCE = 1_609_459_200_000  # 2021-01-01
# 損益から引く費用の倍率。0で費用の前の損益になる。建てるかどうかの判断の費用は変えない
CHARGE_SCALE = 1.0


# {
#   "責務": {"panel": "毎時の格子(判断価格sig・約定価格ent)を銘柄ごとに作り、作業フォルダにキャッシュする"},
#   "引数": {"work": "作業フォルダ"},
#   "戻り値": {"ts": "(T,)格子", "sig": "dict[銘柄->(T,)]", "ent": "dict[銘柄->(T,)]"}
# }
def panel(work: Path):
    f = work / "panel.npz"
    if f.exists():
        z = np.load(f, allow_pickle=True)
        return z["ts"], z["sig"].item(), z["ent"].item()
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    # 終わりの取引日より後の価格は読まない(最後の1時間の収益に要る境の足だけを含める)
    until = (END_DAY + 1) * 86_400_000 - 2 * HOUR_MS + 60_000
    frames = {}
    for s in FX:
        frames[s] = load_hourly(con, "fxcm", s, ("bid", "ask"), SINCE, until_ms=until)
    for k, v in CR.items():
        frames[k] = load_hourly(
            con, "gmo_crypto", v, ("trade",), SINCE, ffill_min=120, until_ms=until
        )
    idx = frames["BTC"].index
    for d in frames.values():
        idx = idx.union(d.index)
    sig = {k: d["sig"].reindex(idx).to_numpy() for k, d in frames.items()}
    ent = {k: d["ent"].reindex(idx).to_numpy() for k, d in frames.items()}
    ts = idx.to_numpy().astype(np.int64)
    np.savez(f, ts=ts, sig=np.array(sig, dtype=object), ent=np.array(ent, dtype=object))
    return ts, sig, ent


# {
#   "責務": {"emit": "ポジションから流れを作って一覧に足す(価格のある時刻だけ有効)"},
#   "引数": {"out": "Streamの一覧", "name": "名前", "group": "群", "ts": "格子", "pos": "ポジション", "ret": "収益(bp)", "cost": "往復費用(bp)"},
#   "副作用": {"out": "Streamを追加する"}
# }
def emit(out, name, group, ts, pos, ret, cost):
    pnl, ntr = position_pnl(pos, ret, cost * CHARGE_SCALE)
    s = hourly_to_stream(name, group, ts, pnl, ntr, np.isfinite(ret), START_DAY, END_DAY)
    if s is not None:
        out.append(s)


# {
#   "責務": {"save": "流れをgz圧縮CSVに保存する"},
#   "引数": {"streams": "Streamの一覧", "path": "保存先"}
# }
def save(streams, path: Path):
    with gzip.open(path, "wt", newline="", encoding="utf-8") as f:
        f.write("stream,group,day,pnl_bp,trades\n")
        for s in streams:
            for d, p, n in zip(s.days, s.pnl_bp, s.trades, strict=True):
                f.write(f"{s.name},{s.group},{int(d)},{p:.4f},{int(n)}\n")


def fam_tech(ts, sig, ent):
    out = []
    rules = [
        ("mom", [6, 24, 72]),
        ("rev", [6, 24, 72]),
        ("donchian", [24, 72, 240]),
        ("rsi", [14, 48]),
        ("boll", [24, 72]),
        ("macross", [6, 24]),
        ("lowvol_rev", [6, 24]),
    ]
    for sym in sig:
        ret = forward_ret_bp(ent[sym])
        for kind, ws in rules:
            for w in ws:
                pos = tech_positions(sig[sym], kind, w)
                emit(out, f"tech:{kind}{w}:{sym}", f"tech:{kind}", ts, pos, ret, cost_rt(sym))
    return out


def fam_season(ts, sig, ent):
    out = []
    dt = pd.to_datetime(ts, unit="ms")
    hod = dt.hour.to_numpy()
    how = (dt.dayofweek * 24 + dt.hour).to_numpy()
    dom = dt.day.to_numpy()
    for sym in sig:
        ret = forward_ret_bp(ent[sym])
        for tag, bucket, hls in (
            ("hod", hod, [60, 250]),
            ("how", how, [60, 150]),
            ("dom", dom * 24 + hod, [12, 36]),
        ):
            for hl in hls:
                f = bucket_forecast(ret, bucket, hl)
                emit(
                    out,
                    f"season:{tag}{hl}:{sym}",
                    f"season:{tag}",
                    ts,
                    np.sign(f),
                    ret,
                    cost_rt(sym),
                )
                # 過去の平均の絶対値が上位の時だけ建てる版
                m = trailing_top_mask(f, 0.3)
                emit(
                    out,
                    f"season:{tag}{hl}top:{sym}",
                    f"season:{tag}top",
                    ts,
                    np.where(m, np.sign(f), 0.0),
                    ret,
                    cost_rt(sym),
                )
    return out


def fam_rel(ts, sig, ent):
    from fx_trader.relative.cross_section import ew_beta, idiosyncratic, market_factor, xs_scores

    out = []
    for basket, syms in (("fx", FX), ("cr", list(CR))):
        lp = np.column_stack([np.log(sig[s]) for s in syms])
        r = np.vstack([np.full((1, len(syms)), np.nan), np.diff(lp, axis=0)])
        f, _ = market_factor(r, "mean")
        beta = ew_beta(r, f, 24 * 90)
        idio = idiosyncratic(r, f, beta)
        rets = {s: forward_ret_bp(ent[s]) for s in syms}
        for w in (6, 24, 72):
            for rev in (False, True):
                sc = xs_scores(idio, w, reversal=rev)
                for j, s in enumerate(syms):
                    tag = "xsrev" if rev else "xsmom"
                    emit(
                        out,
                        f"rel:{tag}{w}:{s}",
                        f"rel:{basket}{tag}",
                        ts,
                        np.nan_to_num(sc[:, j]),
                        rets[s],
                        cost_rt(s),
                    )
    # 暗号資産の対のスプレッド(対数価格比)の平均回帰。2脚の費用
    keys = list(CR)
    for i, a in enumerate(keys):
        for b in keys[i + 1 :]:
            sp = pd.Series(np.log(sig[a]) - np.log(sig[b]))
            for hl in (48, 168):
                m = sp.ewm(halflife=hl, ignore_na=True).mean().shift(1)
                sd = sp.ewm(halflife=hl, ignore_na=True).std().shift(1)
                z = ((sp - m) / sd).to_numpy()
                pos = hysteresis_position(z, 2.0, 0.5)  # z>2でaを売りbを買う(スプレッドの縮小)
                ret = forward_ret_bp(ent[a]) - forward_ret_bp(ent[b])
                emit(
                    out, f"rel:pair{hl}:{a}-{b}", "rel:pair", ts, pos, ret, cost_rt(a) + cost_rt(b)
                )
    return out


def fam_group(ts, sig, ent):
    # 群の先行遅行: 先行側の直前w時間の動きの向きに、遅行側を建てる(順張りと逆張り)
    out = []
    for lead_name, leads, follows in (
        ("btc", ["BTC"], [s for s in CR if s != "BTC"]),
        ("eth", ["ETH"], [s for s in CR if s != "ETH"]),
        ("crmean", [k for k in CR], list(CR)),
        ("fxmean", FX, FX),
    ):
        lead_lp = (
            np.nanmean(np.column_stack([np.log(sig[s]) for s in leads]), axis=1)
            if len(leads) > 1
            else np.log(sig[leads[0]])
        )
        for w in (1, 3, 6, 24):
            lr = lead_lp - pd.Series(lead_lp).shift(w).to_numpy()
            for sym in follows:
                if len(leads) > 1 or lead_name in ("btc", "eth"):
                    own = (
                        lr if lead_name in ("btc", "eth") else lr
                    )  # 群の平均には自分も含む(群の動きに遅れてつく)
                else:
                    own = lr
                ret = forward_ret_bp(ent[sym])
                for rev in (False, True):
                    pos = np.sign(own) * (-1.0 if rev else 1.0)
                    emit(
                        out,
                        f"grp:{lead_name}{w}{'rev' if rev else ''}:{sym}",
                        f"grp:{lead_name}{'rev' if rev else ''}",
                        ts,
                        pos,
                        ret,
                        cost_rt(sym),
                    )
    return out


def fam_pred(ts, sig, ent):
    out = []
    dt = pd.to_datetime(ts, unit="ms")
    hs = np.sin(2 * np.pi * dt.hour / 24)
    hc = np.cos(2 * np.pi * dt.hour / 24)
    for sym in sig:
        s = pd.Series(np.log(sig[sym]))
        lr = s.diff()
        feats = [s - s.shift(w) for w in (1, 3, 6, 24, 72)]
        feats += [lr.rolling(24).std() / lr.rolling(24 * 7).std(), pd.Series(hs), pd.Series(hc)]
        X = np.column_stack([np.asarray(f, dtype=float) for f in feats])
        for h in (1, 4):
            y = forward_ret_bp(ent[sym], h)
            for hl_d in (60, 240):
                pred = ridge_walk_forward(X, y, ts, h, 24.0 * hl_d)
                ret = forward_ret_bp(ent[sym])
                tag = f"ridge{h}h_hl{hl_d}"
                emit(out, f"pred:{tag}:{sym}", f"pred:{tag}", ts, np.sign(pred), ret, cost_rt(sym))
                m = trailing_top_mask(pred, 0.2)
                emit(
                    out,
                    f"pred:{tag}top:{sym}",
                    f"pred:{tag}top",
                    ts,
                    np.where(m, np.sign(pred), 0.0),
                    ret,
                    cost_rt(sym),
                )
    return out


def fam_gap(ts, sig, ent):
    from fx_trader.strategies.weekend_gap import GapSettings, WeekendGapDecider

    out = []
    xs_src = {
        "BTC": np.log(ent["BTC"]),
        "ETH": np.log(ent["ETH"]),
        "crmean": np.nanmean(np.column_stack([np.log(ent[k]) for k in CR]), axis=1),
    }
    for fxs in FX:
        e = ent[fxs]
        ok = np.where(np.isfinite(e))[0]
        gaps = [(ok[i - 1], ok[i]) for i in range(1, len(ok)) if ok[i] - ok[i - 1] > 24]
        for xname, xl in xs_src.items():
            for thr in (10.0, 20.0):
                for hold in (4, 24):
                    dec = WeekendGapDecider(GapSettings(min_n=30, thr_bp=thr, cost_bp=cost_rt(fxs)))
                    days, pnl, ntr = [], [], []
                    for a, b in gaps:
                        x_bp = 1e4 * (xl[b] - xl[a])
                        gap_bp = 1e4 * (e[b] / e[a] - 1.0)
                        c = b + 1  # 再開の最初の格子で分かったギャップに、次の格子で入る
                        if (
                            c + hold >= len(e)
                            or not np.isfinite(e[c])
                            or not np.isfinite(e[c + hold])
                        ):
                            continue
                        post = 1e4 * (e[c + hold] / e[c] - 1.0)
                        d = dec.decide(x_bp, gap_bp)
                        net = dec.settle(x_bp, gap_bp, d, post)
                        if net is not None:
                            days.append(int(trading_day(ts[c])))
                            # 判断と学びは元の費用のまま。出力の損益だけ費用の倍率を直す
                            pnl.append(net + (1.0 - CHARGE_SCALE) * cost_rt(fxs))
                            ntr.append(1)
                    # 判断できた全ての再開日を有効な日にする(建てなかった日は0)
                    allday = sorted(
                        {int(trading_day(ts[b + 1])) for a, b in gaps if b + 1 < len(ts)}
                    )
                    dd = {d: 0.0 for d in allday}
                    nn = {d: 0 for d in allday}
                    for d, p, n in zip(days, pnl, ntr, strict=True):
                        dd[d] += p
                        nn[d] += n
                    keep = [d for d in allday if START_DAY <= d <= END_DAY]
                    if keep:
                        out.append(
                            Stream(
                                f"gap:{xname}_t{int(thr)}_h{hold}:{fxs}",
                                f"gap:{xname}",
                                np.array(keep),
                                np.array([dd[d] for d in keep]),
                                np.array([nn[d] for d in keep]),
                            )
                        )
    return out


def fam_macro(ts, sig, ent):
    con = sqlite3.connect(f"file:{AUX_DB}?mode=ro", uri=True)
    series = ["^GSPC", "^IXIC", "^N225", "^VIX", "^TNX", "DX-Y.NYB", "GC=F", "CL=F"]
    tgt = FX + ["BTC", "ETH", "SOL", "XRP"]
    d0 = int(trading_day(ts[0])) + 1
    d1 = int(trading_day(ts[-1]))
    days = np.arange(d0, d1 + 1)
    start_ms = days * 86_400_000 - 2 * HOUR_MS  # 取引日の始まり(日本時間7:00)
    out = []
    for sname in series:
        rows = con.execute(
            "select start_ms, close from bars where source='yahoo_1d' and symbol=? "
            "and start_ms<? order by start_ms",
            (sname, (END_DAY + 1) * 86_400_000),
        ).fetchall()
        # 手元に日足がない系列は、流れを作らない(値のない0の流れを出さない)
        if not rows:
            continue
        s = pd.Series({int(a) // 86_400_000: float(b) for a, b in rows})
        xr = np.log(s).diff()
        # 取引日nの値: 日付n-1の足の収益(その日の終値は取引日nの7:00までに分かっている)
        x = xr.reindex(days - 1).to_numpy()
        for t in tgt:
            e = pd.Series(ent[t], index=ts)
            p0 = e.reindex(start_ms).to_numpy()
            p1 = e.reindex(start_ms + 86_400_000).to_numpy()
            y = 1e4 * (p1 / p0 - 1.0)
            c = cost_rt(t) * CHARGE_SCALE
            for hl in (120, 365):
                for variant in ("all", "big"):
                    # 直前までの減衰つき回帰の傾き(原点を通る)。取引日nの傾きは、n-1日までの(x,y)から
                    ok = np.isfinite(x) & np.isfinite(y)
                    sxy = (
                        pd.Series(np.where(ok, x * y, 0.0))
                        .ewm(halflife=hl)
                        .mean()
                        .shift(1)
                        .to_numpy()
                    )
                    sxx = (
                        pd.Series(np.where(ok, x * x, 0.0))
                        .ewm(halflife=hl)
                        .mean()
                        .shift(1)
                        .to_numpy()
                    )
                    beta = sxy / np.where(sxx > 0, sxx, np.nan)
                    pos = np.sign(beta * x)
                    if variant == "big":
                        sd = (
                            pd.Series(np.where(ok, x, np.nan))
                            .abs()
                            .rolling(250, min_periods=60)
                            .mean()
                            .shift(1)
                            .to_numpy()
                        )
                        pos = np.where(np.abs(x) > 1.0 * sd, pos, 0.0)
                    pos = np.where(np.isfinite(y), np.nan_to_num(pos), 0.0)
                    prev = np.concatenate([[0.0], pos[:-1]])
                    pnl = pos * np.nan_to_num(y) - 0.5 * c * np.abs(pos - prev)
                    ntr = (np.abs(pos - prev) > 1e-9).astype(np.int64)
                    valid = np.isfinite(y) & (days >= START_DAY) & (days <= END_DAY)
                    if valid.any():
                        out.append(
                            Stream(
                                f"macro:{sname}_hl{hl}{variant}:{t}",
                                f"macro:{sname}",
                                days[valid],
                                pnl[valid],
                                ntr[valid],
                            )
                        )
    return out


def fam_minll(work):
    # 分足の先行遅行: 先行側のw分の動きがzσを超えたら、遅行側を同じ向きに建てて保有分後に閉じる(1分遅れで入る、重なりは保有中は見送り)
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    since = 1_704_067_200_000  # 2024-01-01
    px = {}
    for k, v in CR.items():
        rows = con.execute(
            "select start_ms, close from bars where source='gmo_crypto' and symbol=? and timeframe='1m' and price_type='trade' and start_ms>=?",
            (v, since),
        ).fetchall()
        s = pd.Series({int(a) // 60000: float(b) for a, b in rows})
        px[k] = s
    idx = np.arange(
        min(s.index.min() for s in px.values()), max(s.index.max() for s in px.values()) + 1
    )
    px = {k: s.reindex(idx).ffill(limit=3).to_numpy() for k, s in px.items()}
    ts_min = idx * 60000
    out = []
    for lead, follows in (
        ("BTC", [s for s in CR if s != "BTC"]),
        ("ETH", ["BTC", "XRP", "SOL", "DOGE", "LTC"]),
    ):
        lp = np.log(px[lead])
        r1 = pd.Series(np.diff(lp, prepend=np.nan))
        for w in (1, 5):
            lw = lp - pd.Series(lp).shift(w).to_numpy()
            sd = r1.rolling(60 * 6).std().shift(1).to_numpy() * np.sqrt(w)
            z = lw / sd
            for thr in (2.0, 3.0):
                ev = np.where(np.abs(z) > thr)[0]
                for hold in (5, 15):
                    keep, last = [], -(10**9)
                    for i in ev:
                        if i - last >= hold:
                            keep.append(i)
                            last = i
                    k = np.array(keep, dtype=int)
                    k = k[(k + 1 + hold) < len(idx)]
                    for f in follows:
                        pf = px[f]
                        a, b = pf[k + 1], pf[k + 1 + hold]
                        side = np.sign(z[k])
                        pnl = side * 1e4 * (b / a - 1.0) - cost_rt(f)
                        okp = np.isfinite(pnl)
                        day = trading_day(ts_min[k][okp])
                        valid_days = np.unique(trading_day(ts_min[np.isfinite(pf)]))
                        valid_days = valid_days[(valid_days >= START_DAY) & (valid_days <= END_DAY)]
                        pdict = pd.Series(pnl[okp]).groupby(day).agg(["sum", "size"])
                        pv = pdict["sum"].reindex(valid_days).fillna(0.0).to_numpy()
                        nv = pdict["size"].reindex(valid_days).fillna(0).to_numpy().astype(np.int64)
                        out.append(
                            Stream(
                                f"minll:{lead}{w}m_z{int(thr)}_h{hold}:{f}",
                                f"minll:{lead}",
                                valid_days,
                                pv,
                                nv,
                            )
                        )
    return out


FAMS = {
    "tech": fam_tech,
    "season": fam_season,
    "rel": fam_rel,
    "grp": fam_group,
    "pred": fam_pred,
    "gap": fam_gap,
    "macro": fam_macro,
}


# {
#   "責務": {"main": "価格の置き場、終わりの日、出力先、費用の倍率を受けて、1つの群の流れを作って保存する"},
#   "引数": [],
#   "戻り値": [],
#   "副作用": ["流れのファイルと作業フォルダの控えを書きます"]
# }
def main():
    global DB, AUX_DB, END_DAY, CHARGE_SCALE
    ap = argparse.ArgumentParser(description="未流れ化の手法を流れにする")
    ap.add_argument("work", type=Path)
    ap.add_argument("family", choices=[*FAMS, "minll"])
    ap.add_argument("--db", default=DB)
    ap.add_argument("--aux-db", default=AUX_DB)
    ap.add_argument("--end-day", type=int, default=END_DAY)
    ap.add_argument("--charge-scale", type=float, default=1.0, help="損益から引く費用の倍率")
    ap.add_argument("--out", type=Path, default=Path("/home/user/fx-trader/results/streams"))
    args = ap.parse_args()
    DB, AUX_DB, END_DAY = args.db, args.aux_db, args.end_day
    CHARGE_SCALE = args.charge_scale
    args.work.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.family == "minll" and CHARGE_SCALE != 1.0:
        ap.error("minllは費用の倍率に対応していません")
    if args.family == "minll":
        res = fam_minll(args.work)
    else:
        ts, sig, ent = panel(args.work)
        res = FAMS[args.family](ts, sig, ent)
    save(res, args.out / f"flow_{args.family}.csv.gz")
    print(args.family, len(res), "本", sum(len(s.days) for s in res), "行")


if __name__ == "__main__":
    main()
