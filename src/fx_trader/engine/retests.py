# {
#   "責務": {"retests": "登録簿の案の再検定の実体。ticks1s(1秒集計の約定)と results/streams(日損益の流れ)から、事前登録(config/ideas/prereg.toml)の仕様どおりに測る"},
#   "補足": [
#     "T系: Binance BTCUSDT(先行)→GMOレバレッジ(追随)の先行遅行の変形。約定は売買差を払う価格(次の約定)で、手数料0",
#     "S系: 流れの選択・重み・ゲートの変形。選択は『その日より前』の窓だけ(未来を使わない)",
#     "結果は全て、期間全体と前半・後半・直近の窓、日勝率とWilson下限・日シャープ・ソルティノ・最悪の日・CVaR・最大DD・稼働日で並べる(単一指標にしない)",
#     "重い処理は呼び出し側で nice -n 10 と OMP_NUM_THREADS=1 を付ける。月ごとに読み、1銘柄ずつ処理して、メモリを抑える"
#   ]
# }
import math
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.engine.registry import (
    ROOT,
    STREAM_DIR,
    TICKS_DIR,
    data_state,
    one_sided_p,
    retest,
)
from fx_trader.integration.streams import check_day_pnl

FOLLOWERS = ("BTC", "ETH", "DOGE", "XRP")
MONTHS = ("2025-01", "2025-02", "2025-03", "2025-04", "2025-05")
MAXWAIT = 10
# 全期間のデータで選んだ規則・組み合わせ(後知恵を含む)の流れ。主要な流れ系の試験では除き、感度の確認でだけ入れる
ACAUSAL = ("combo_combinations", "combo_singles", "discovery_rules")
OUT_DIR = ROOT / "results" / "ideas"


# ---------------------------------------------------------------- 共通の指標


# {
#   "責務": {"wilson_lower": "日勝率のWilson下限(95%)"},
#   "引数": {"k": "勝ち日数", "n": "日数"}, "戻り値": {"lo": "下限(0〜1)"}
# }
def wilson_lower(k: int, n: int, z: float = 1.96) -> float:
    if n == 0:
        return float("nan")
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    s = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - s) / d


# {
#   "責務": {"day_metrics": "日損益の系列から、複数の指標(期待値・日勝率と下限・日シャープ・ソルティノ・最悪の日・CVaR・最大DD・稼働日)を出す"},
#   "引数": {"s": "日損益(bp)のSeries(index=日)。取引の無い日は含めない", "n_trades": "取引数"},
#   "戻り値": {"m": "指標の辞書"}
# }
def day_metrics(s: pd.Series, n_trades: int = 0) -> dict:
    x = s.to_numpy(float)
    n = len(x)
    if n == 0:
        return {"days": 0, "trades": n_trades}
    sd = x.std(ddof=1) if n > 1 else float("nan")
    dn = np.sqrt(np.mean(np.minimum(x, 0) ** 2))
    k = int((x > 0).sum())
    cum = np.cumsum(x)
    q = np.sort(x)[: max(1, int(0.05 * n))]
    return {
        "days": n,
        "trades": n_trades,
        "mean_day_bp": float(x.mean()),
        "win": k / n,
        "win_lo": wilson_lower(k, n),
        "sharpe": float(x.mean() / sd) if sd and sd > 0 else float("nan"),
        "sortino": float(x.mean() / dn) if dn > 0 else float("nan"),
        "worst": float(x.min()),
        "cvar5": float(q.mean()),
        "maxdd": float((np.maximum.accumulate(cum) - cum).max()),
        "per_trade_bp": float(x.sum() / n_trades) if n_trades else float("nan"),
        "p": one_sided_p(list(x)),
    }


# {
#   "責務": {"windows": "全期間・前半・後半・直近90/180/365日の指標を並べる"},
#   "引数": {"s": "日損益のSeries(index=日、昇順)", "n_trades": "取引数"},
#   "戻り値": {"w": "{窓名: 指標の辞書}"}
# }
def windows(s: pd.Series, n_trades: int = 0) -> dict:
    s = s.sort_index()
    h = len(s) // 2
    out = {
        "all": day_metrics(s, n_trades),
        "half1": day_metrics(s.iloc[:h]),
        "half2": day_metrics(s.iloc[h:]),
    }
    if len(s):
        last = s.index.max()
        for w in (90, 180, 365):
            out[f"last{w}"] = day_metrics(s[s.index > last - w])
    return out


# ---------------------------------------------------------------- ティック系


# {
#   "責務": {"_ffill": "NaNを直前の値で埋める(先頭のNaNは残る)"}, "引数": {"a": "配列"}, "戻り値": {"b": "埋めた配列"}
# }
def _ffill(a: np.ndarray) -> np.ndarray:
    idx = np.where(~np.isnan(a), np.arange(len(a)), 0)
    np.maximum.accumulate(idx, out=idx)
    out = a[idx]
    out[: np.argmax(~np.isnan(a))] = np.nan
    return out


# {
#   "責務": {"_roll_sum": "直近w個(当該を含む)の和。先頭のw-1個はNaN"}, "引数": {"a": "配列", "w": "窓"}, "戻り値": {"s": "和"}
# }
def _roll_sum(a: np.ndarray, w: int) -> np.ndarray:
    c = np.concatenate([[0.0], np.cumsum(np.nan_to_num(a))])
    out = np.full(len(a), np.nan)
    out[w - 1 :] = c[w:] - c[:-w]
    return out


# {
#   "責務": {"_roll_std": "直近w個の標準偏差(1つ前までの値で、当該を含めない)"}, "引数": {"a": "配列", "w": "窓"}, "戻り値": {"sd": "標準偏差"}
# }
def _roll_std(a: np.ndarray, w: int) -> np.ndarray:
    s1, s2 = _roll_sum(a, w), _roll_sum(a * a, w)
    var = np.maximum(s2 / w - (s1 / w) ** 2, 0)
    sd = np.sqrt(var)
    out = np.full(len(a), np.nan)
    out[1:] = sd[:-1]
    return out


# {
#   "責務": {"Month": "1か月分の先行(Binance)の1秒配列。追随の銘柄を渡して Follower を作る"},
#   "フィールド": {"t0": "先頭の秒", "bn": "BinanceのBTC価格(1秒、前方埋め)", "bq": "買い数量", "sq": "売り数量"}
# }
class Month:
    # {"責務": {"__init__": "月のBinance配列を読み、1秒の等間隔に直す"}, "引数": {"ym": "'2025-01'"}}
    def __init__(self, ym: str):
        d = np.load(TICKS_DIR / "bn_BTCUSDT" / f"{ym}.npz")
        t = d["t"]
        self.t0, self.n = int(t[0]), int(t[-1] - t[0] + 1)
        ix = (t - self.t0).astype(np.int64)
        self.bn = np.full(self.n, np.nan)
        self.bn[ix] = d["last"]
        self.bn = _ffill(self.bn)
        self.bq, self.sq = np.zeros(self.n), np.zeros(self.n)
        self.bq[ix], self.sq[ix] = d["buy_qty"], d["sell_qty"]


# {
#   "責務": {"Follower": "GMOの1銘柄の1か月。約定の疎な配列(約定の検索用)と、1秒の中値・売買価格の配列を持つ"},
#   "フィールド": {"mid": "中値(1秒)", "ask": "最後の買い約定価格(前方埋め)", "bid": "最後の売り約定価格", "nt": "直近30秒に約定のあった秒数", "tb/pb": "買い約定の時刻・価格", "ts/ps": "売り約定の時刻・価格"}
# }
class Follower:
    # {"責務": {"__init__": "GMOの月の配列を、先行の時間軸(t0,n)にそろえる"}, "引数": {"sym": "'ETH'など", "ym": "月", "m": "Month"}}
    def __init__(self, sym: str, ym: str, m: Month):
        g = np.load(TICKS_DIR / f"gmo_{sym}_JPY" / f"{ym}.npz")
        t, bn_, sn_ = g["t"], g["buy_n"], g["sell_n"]
        bm, sm = bn_ > 0, sn_ > 0
        self.tb, self.pb, self.ts, self.ps = t[bm], g["buy_first"][bm], t[sm], g["sell_first"][sm]
        self.tb_last, self.pb_last, self.ts_last, self.ps_last = (
            t[bm],
            g["buy_last"][bm],
            t[sm],
            g["sell_last"][sm],
        )
        n, t0 = m.n, m.t0
        ask, bid = np.full(n, np.nan), np.full(n, np.nan)
        ia, ib = (self.tb - t0), (self.ts - t0)
        okb, oks = (ia >= 0) & (ia < n), (ib >= 0) & (ib < n)
        ask[ia[okb]] = self.pb_last[okb]
        bid[ib[oks]] = self.ps_last[oks]
        self.ask, self.bid = _ffill(ask), _ffill(bid)
        self.mid = (self.ask + self.bid) / 2
        act = np.zeros(n)
        it = t - t0
        okt = (it >= 0) & (it < n)
        act[it[okt]] = 1.0
        self.nt = _roll_sum(act, 30)


# {
#   "責務": {"_fill": "指定の時刻以降の最初の約定(価格・時刻)を返す。待ちが長い・無い時は無効"},
#   "引数": {"tt": "約定の時刻配列", "pp": "価格配列", "ts": "要求の時刻(配列)", "maxwait": "許す待ち(秒)"},
#   "戻り値": {"(px, tf, ok)": "価格・約定時刻・有効のマスク"}
# }
def _fill(tt: np.ndarray, pp: np.ndarray, ts: np.ndarray, maxwait: int = MAXWAIT):
    if len(tt) == 0:
        z = np.zeros(len(ts))
        return z, z.astype(np.int64), np.zeros(len(ts), bool)
    j = np.searchsorted(tt, ts)
    ok = j < len(tt)
    jj = np.minimum(j, len(tt) - 1)
    tf = tt[jj]
    return pp[jj], tf, ok & ((tf - ts) <= maxwait)


# {
#   "責務": {"signals": "窓wの先行遅行の合図の配列(残差z、残差bp、向き)を作る。先行はBinance価格か、渡した配列"},
#   "引数": {"lead": "先行の価格(1秒)", "fol": "追随の中値(1秒)", "w": "窓(秒)", "thr": "閾値(σ)"},
#   "戻り値": {"z": "残差のzスコア(配列)", "r_bp": "残差(bp)"}
# }
def signals(lead: np.ndarray, fol: np.ndarray, w: int, thr: float = 3.0):
    ll, lf = np.log(lead), np.log(fol)
    L = np.full(len(lead), np.nan)
    F = np.full(len(lead), np.nan)
    L[w:], F[w:] = ll[w:] - ll[:-w], lf[w:] - lf[:-w]
    r1 = np.full(len(lead), np.nan)
    r1[1:] = np.diff(ll)
    sd = _roll_std(r1, 3600) * math.sqrt(w)
    r = L - F
    with np.errstate(invalid="ignore", divide="ignore"):
        z = r / sd
    return z, r * 1e4


# {
#   "責務": {"run_trades": "合図の候補から、重なりなしで取引を実行する。入りと出は売買差を払う次の約定。出の方式は時間・Binanceの戻り・利確"},
#   "処理": ["候補の入りの約定を一括で引く", "取引を1件ずつ、出を決めて、出の時刻までの候補を飛ばす"],
#   "引数": {"m": "Month", "f": "Follower", "cand": "候補の秒インデックス(昇順)", "dirs": "向き(+1買い)", "h": "保有(秒)", "d": "遅延(秒)", "exit": "'time'|'revert'|'tp'", "revert_bp": "戻りのbp", "tp_bp": "候補ごとの利確bp(配列)"},
#   "戻り値": {"tr": "取引のDataFrame(i,dir,t_in,t_out,px_in,px_out,pnl)"}
# }
def run_trades(
    m: Month, f: Follower, cand, dirs, h=30, d=1, exit="time", revert_bp=2.0, tp_bp=None
) -> pd.DataFrame:
    if len(cand) == 0:
        return pd.DataFrame(columns=["i", "dir", "t_in", "t_out", "px_in", "px_out", "pnl"])
    ts = m.t0 + cand + d
    pb, tfb, okb = _fill(f.tb, f.pb, ts)
    ps, tfs, oks = _fill(f.ts, f.ps, ts)
    isl = dirs > 0
    px_in, t_in, ok = np.where(isl, pb, ps), np.where(isl, tfb, tfs), np.where(isl, okb, oks)
    keep = np.where(ok)[0]
    cand, dirs, px_in, t_in = cand[keep], dirs[keep], px_in[keep], t_in[keep]
    ct = m.t0 + cand
    rows, busy, p = [], -1, 0
    while p < len(cand):
        i, dr, ti, pi = int(cand[p]), int(dirs[p]), int(t_in[p]), float(px_in[p])
        t_target = ti + h
        if exit == "revert":
            ref = math.log(m.bn[i])
            lo, hi = ti - m.t0, ti - m.t0 + h
            seg = np.log(m.bn[lo : hi + 1]) - ref
            fav = dr * seg * 1e4
            runmax = np.maximum.accumulate(np.maximum(fav, 0))
            drop = runmax[:-1] - fav[:-1]
            hit = np.where(drop >= revert_bp)[0]
            if len(hit):
                t_target = ti + int(hit[0]) + 1
        elif exit == "tp" and tp_bp is not None:
            tgt = pi * (1 + dr * tp_bp[keep[p]] * 1e-4)
            tt, pp = (f.ts_last, f.ps_last) if dr > 0 else (f.tb_last, f.pb_last)
            a, b = np.searchsorted(tt, ti + 1), np.searchsorted(tt, ti + h, "right")
            seg = pp[a:b]
            hit = np.where(seg >= tgt)[0] if dr > 0 else np.where(seg <= tgt)[0]
            if len(hit):
                rows.append(
                    (
                        i,
                        dr,
                        ti,
                        int(tt[a + hit[0]]),
                        pi,
                        float(seg[hit[0]]),
                        dr * (seg[hit[0]] - pi) / pi * 1e4,
                    )
                )
                busy = int(tt[a + hit[0]])
                p = int(np.searchsorted(ct, busy, "right"))
                continue
        tt, pp = (f.ts, f.ps) if dr > 0 else (f.tb, f.pb)
        pe, te, oke = _fill(tt, pp, np.array([t_target]), maxwait=120)
        if oke[0]:
            rows.append((i, dr, ti, int(te[0]), pi, float(pe[0]), dr * (pe[0] - pi) / pi * 1e4))
            busy = int(te[0])
        else:
            busy = t_target
        p = int(np.searchsorted(ct, busy, "right"))
    return pd.DataFrame(rows, columns=["i", "dir", "t_in", "t_out", "px_in", "px_out", "pnl"])


# {
#   "責務": {"b0_features": "基準B0の合図の候補と、条件・特徴(残差z・bp・約定のある秒数・taker差z・出来高・日本時間の時)を作る"},
#   "引数": {"m": "Month", "f": "Follower", "w": "窓(秒)", "thr": "閾値"},
#   "戻り値": {"dict": "cand, dirs, z, r_bp, nt, zi, vol10, hour"}
# }
def b0_features(
    m: Month, f: Follower, w: int = 10, thr: float = 3.0, lead=None, sigma_lead=None
) -> dict:
    lead = m.bn if lead is None else lead
    z, rbp = signals(lead, f.mid, w, thr)
    ok = np.isfinite(z) & (np.abs(z) >= thr) & (np.arange(len(z)) > 3700)
    cand = np.where(ok)[0]
    net, tot = _roll_sum(m.bq - m.sq, 10), _roll_sum(m.bq + m.sq, 10)
    with np.errstate(invalid="ignore", divide="ignore"):
        I = net / tot
    zi = I / _roll_std(np.nan_to_num(I), 3600)
    hour = (((m.t0 + np.arange(m.n)) + 9 * 3600) // 3600) % 24
    return {
        "cand": cand,
        "dirs": np.sign(z[cand]).astype(int),
        "z": z[cand],
        "r_bp": rbp[cand],
        "nt": f.nt[cand],
        "zi": zi[cand],
        "vol10": tot[cand],
        "hour": hour[cand].astype(int),
        "I": I[cand],
    }


# {
#   "責務": {"_day": "約定時刻(秒)を、日本時間7:00区切りの日(エポック日)にする"}, "引数": {"t": "秒の配列"}, "戻り値": {"day": "日"}
# }
def _day(t) -> np.ndarray:
    return (np.asarray(t) + 7200) // 86400


# {
#   "責務": {"tick_all": "ティック系の全試験(T1〜T19)を月ごとに計算し、仕様名→取引の表を返す。1銘柄ずつ処理してメモリを抑える"},
#   "引数": {"months": "月のタプル"},
#   "戻り値": {"trades": "{'T1:ETH:w3h10': DataFrame(pnl, t_in, ...)}、'fill:...'は約定率の辞書"}
# }
def tick_all(months=MONTHS) -> tuple[dict, dict]:
    T: dict[str, list] = {}
    info: dict[str, dict] = {}

    def put(key, df, extra=None):
        if len(df):
            df = df.copy()
            for k, v in (extra or {}).items():
                df[k] = v
            T.setdefault(key, []).append(df)

    for ym in months:
        m = Month(ym)
        btc = Follower("BTC", ym, m)
        zbtc, _ = signals(m.bn, btc.mid, 10)
        sbtc = np.where(np.isfinite(zbtc) & (np.abs(zbtc) >= 3), np.sign(zbtc), 0.0)
        up10, dn10 = (
            _roll_sum((sbtc > 0).astype(float), 10),
            _roll_sum((sbtc < 0).astype(float), 10),
        )
        for sym in FOLLOWERS:
            f = btc if sym == "BTC" else Follower(sym, ym, m)
            B = b0_features(m, f)
            feats = {k: B[k] for k in ("z", "r_bp", "nt", "zi", "vol10", "hour")}
            base = run_trades(m, f, B["cand"], B["dirs"])
            # 取引に特徴を付ける(i から候補の位置へ)
            pos = np.searchsorted(B["cand"], base["i"].to_numpy())
            for k, v in feats.items():
                base[k] = v[pos]
            base["I"] = B["I"][pos]
            put(f"B0:{sym}", base)
            # T1 窓と保有
            for w, h in ((3, 10), (30, 60), (60, 120)):
                Bw = b0_features(m, f, w=w)
                put(f"T1:{sym}:w{w}h{h}", run_trades(m, f, Bw["cand"], Bw["dirs"], h=h))
            put(f"T1:{sym}:w10h30", base)
            # T2 taker差
            net, tot = _roll_sum(m.bq - m.sq, 10), _roll_sum(m.bq + m.sq, 10)
            with np.errstate(invalid="ignore", divide="ignore"):
                I = net / tot
            ziall = I / _roll_std(np.nan_to_num(I), 3600)
            c2 = np.where(np.isfinite(ziall) & (np.abs(ziall) >= 3) & (np.arange(m.n) > 3700))[0]
            put(f"T2:{sym}", run_trades(m, f, c2, np.sign(ziall[c2]).astype(int)))
            # T3 合意
            g = (np.sign(B["I"]) == B["dirs"]) & (np.abs(B["zi"]) >= 1)
            put(f"T3:{sym}", run_trades(m, f, B["cand"][g], B["dirs"][g]))
            # T4 流動性、T5 時間帯、T7 残差、T17 指標の代用
            for nm, g in (("thin", B["nt"] <= 3), ("thick", B["nt"] >= 4)):
                put(f"T4:{sym}:{nm}", run_trades(m, f, B["cand"][g], B["dirs"][g]))
            hr = B["hour"]
            night = np.isin(hr, list(range(0, 6)) + [9, 10, 11] + [21, 22, 23])
            for nm, g in (("night", night), ("rest", ~night)):
                put(f"T5:{sym}:{nm}", run_trades(m, f, B["cand"][g], B["dirs"][g]))
            put(
                f"T7:{sym}",
                run_trades(
                    m, f, B["cand"][np.abs(B["r_bp"]) >= 4], B["dirs"][np.abs(B["r_bp"]) >= 4]
                ),
            )
            utc = (m.t0 + B["cand"]) % 86400
            dow = ((m.t0 + B["cand"]) // 86400 + 4) % 7
            ev = (
                (utc >= 12 * 3600 + 1800) & (utc < 12 * 3600 + 2400)
                | (utc >= 13 * 3600 + 1800) & (utc < 13 * 3600 + 2400)
            ) & (dow < 5)
            for nm, g in (("event", ev), ("other", ~ev)):
                put(f"T17:{sym}:{nm}", run_trades(m, f, B["cand"][g], B["dirs"][g]))
            # T6 戻りの出口
            put(f"T6:{sym}", run_trades(m, f, B["cand"], B["dirs"], exit="revert", revert_bp=2.0))
            # T8 遅い型
            for w, h, d in ((60, 300, 5), (30, 180, 3)):
                Bs = b0_features(m, f, w=w)
                put(f"T8:{sym}:w{w}h{h}", run_trades(m, f, Bs["cand"], Bs["dirs"], h=h, d=d))
            # T9 利確
            tp = np.maximum(np.abs(B["r_bp"]) * 0.8, 1.0)
            put(f"T9:{sym}:tp", run_trades(m, f, B["cand"], B["dirs"], exit="tp", tp_bp=tp))
            # T11 遅延
            for d in (2, 3, 5):
                put(f"T11:{sym}:d{d}", run_trades(m, f, B["cand"], B["dirs"], d=d))
            put(f"T11:{sym}:d1", base)
            # T12 メイカー
            put(*_maker(m, f, B, sym, info))
            put(*_maker_exit(m, f, B, sym, base, info))
            # T13 アンサンブルと銘柄合意
            zs = [signals(m.bn, f.mid, w)[0] for w in (3, 10, 30)]
            allpos = (zs[0] > 0) & (zs[1] > 0) & (zs[2] > 0)
            allneg = (zs[0] < 0) & (zs[1] < 0) & (zs[2] < 0)
            zm = np.nanmean(np.abs(np.vstack(zs)), axis=0)
            c13 = np.where((allpos | allneg) & (zm >= 3) & (np.arange(m.n) > 3700))[0]
            put(f"T13a:{sym}", run_trades(m, f, c13, np.where(allpos[c13], 1, -1)))
            if sym != "BTC":
                same = np.where(B["dirs"] > 0, up10[B["cand"]] > 0, dn10[B["cand"]] > 0)
                put(f"T13b:{sym}", run_trades(m, f, B["cand"][same], B["dirs"][same]))
                # T18 群のキャッチアップ(先行=GMO BTC)
                z18, _ = signals(btc.mid, f.mid, 10)
                c18 = np.where(np.isfinite(z18) & (np.abs(z18) >= 3) & (np.arange(m.n) > 3700))[0]
                put(f"T18:{sym}", run_trades(m, f, c18, np.sign(z18[c18]).astype(int)))
            # T16 精算
            put(f"T16:{sym}", _settle(m, f))
            # T19 乖離(BTCのみ)
            if sym == "BTC":
                p = np.log(f.mid) - np.log(m.bn)
                mu = _roll_sum(np.nan_to_num(p), 86400) / 86400
                sd = _roll_std(np.nan_to_num(p), 86400)
                dev = np.full(m.n, np.nan)
                dev[1:] = (p[1:] - mu[:-1]) / sd[1:]
                c19 = np.where(np.isfinite(dev) & (np.abs(dev) >= 3) & (np.arange(m.n) > 86500))[0]
                for h in (60, 300):
                    put(
                        f"T19:{sym}:h{h}",
                        run_trades(m, f, c19, -np.sign(dev[c19]).astype(int), h=h),
                    )
            if sym != "BTC":
                del f
        del m, btc
    out = {k: pd.concat(v, ignore_index=True) for k, v in T.items()}
    return out, info


# {
#   "責務": {"_maker": "T12(a) 入りをメイカー(指値)にする。指値は追随の最後の売り(買い)約定価格。10秒以内に約定すれば指値の価格、出は成行"},
#   "引数": {"m": "Month", "f": "Follower", "B": "b0の特徴", "sym": "銘柄", "info": "約定率の記録(更新する)"},
#   "戻り値": {"(key, df)": "仕様名と取引表"}
# }
def _maker(m, f, B, sym, info):
    rows, busy, p = [], -1, 0
    cand, dirs = B["cand"], B["dirs"]
    ct = m.t0 + cand
    nreq = nfill = 0
    while p < len(cand):
        i, dr = int(cand[p]), int(dirs[p])
        t_sig = m.t0 + i
        lim = f.bid[i] if dr > 0 else f.ask[i]
        if not np.isfinite(lim):
            p += 1
            continue
        nreq += 1
        tt, pp = (f.ts, f.ps) if dr > 0 else (f.tb, f.pb)
        a, b = np.searchsorted(tt, t_sig + 1), np.searchsorted(tt, t_sig + MAXWAIT, "right")
        seg = pp[a:b]
        hit = np.where(seg <= lim)[0] if dr > 0 else np.where(seg >= lim)[0]
        if not len(hit):
            p = int(
                np.searchsorted(ct, t_sig + MAXWAIT, "right")
            )  # 指値の待ちの間の候補は同じ試行として数える
            continue
        nfill += 1
        t_in = int(tt[a + hit[0]])
        te_t, te_p = (f.ts, f.ps) if dr > 0 else (f.tb, f.pb)
        pe, te, ok = _fill(te_t, te_p, np.array([t_in + 30]), maxwait=120)
        if ok[0]:
            rows.append(
                (i, dr, t_in, int(te[0]), lim, float(pe[0]), dr * (pe[0] - lim) / lim * 1e4)
            )
            busy = int(te[0])
        else:
            busy = t_in + 30
        p = int(np.searchsorted(ct, busy, "right"))
    info[f"T12a:{sym}"] = info.get(f"T12a:{sym}", {"req": 0, "fill": 0})
    info[f"T12a:{sym}"]["req"] += nreq
    info[f"T12a:{sym}"]["fill"] += nfill
    return f"T12a:{sym}", pd.DataFrame(
        rows, columns=["i", "dir", "t_in", "t_out", "px_in", "px_out", "pnl"]
    )


# {
#   "責務": {"_maker_exit": "T12(b) 入りは成行(B0と同じ)、出は保有後の最後の逆側約定価格に指値し、10秒以内に約定すればその価格、無ければ成行"},
#   "引数": {"m": "Month", "f": "Follower", "B": "b0の特徴", "sym": "銘柄", "base": "B0の取引", "info": "約定率の記録"},
#   "戻り値": {"(key, df)": "仕様名と取引表"}
# }
def _maker_exit(m, f, B, sym, base, info):
    rows, nreq, nfill = [], 0, 0
    for r in base.itertuples():
        dr, te0 = int(r.dir), int(r.t_in) + 30
        k = te0 - m.t0
        lim = f.ask[k] if dr > 0 else f.bid[k]
        got = None
        if np.isfinite(lim):
            nreq += 1
            tt, pp = (f.tb, f.pb) if dr > 0 else (f.ts, f.ps)
            a, b = np.searchsorted(tt, te0 + 1), np.searchsorted(tt, te0 + MAXWAIT, "right")
            seg = pp[a:b]
            hit = np.where(seg >= lim)[0] if dr > 0 else np.where(seg <= lim)[0]
            if len(hit):
                got = (lim, int(tt[a + hit[0]]))
                nfill += 1
        if got is None:
            got = (r.px_out, int(r.t_out))
        rows.append(
            (r.i, dr, r.t_in, got[1], r.px_in, got[0], dr * (got[0] - r.px_in) / r.px_in * 1e4)
        )
    info[f"T12b:{sym}"] = info.get(f"T12b:{sym}", {"req": 0, "fill": 0})
    info[f"T12b:{sym}"]["req"] += nreq
    info[f"T12b:{sym}"]["fill"] += nfill
    return f"T12b:{sym}", pd.DataFrame(
        rows, columns=["i", "dir", "t_in", "t_out", "px_in", "px_out", "pnl"]
    )


# {
#   "責務": {"_settle": "T16 資金調達の精算(UTC 0・8・16時)の60秒前から60秒後まで、直前8時間のBinanceの動きの逆に建てる"},
#   "引数": {"m": "Month", "f": "Follower"}, "戻り値": {"df": "取引表"}
# }
def _settle(m, f) -> pd.DataFrame:
    rows = []
    day0 = (m.t0 // 86400 + 1) * 86400
    for dsec in range(day0, m.t0 + m.n - 3600, 86400):
        for hh in (0, 8, 16):
            ts = dsec + hh * 3600
            i = ts - m.t0 - 60
            if i < 8 * 3600 or i + 200 >= m.n:
                continue
            mv = math.log(m.bn[i] / m.bn[i - 8 * 3600])
            dr = -1 if mv > 0 else 1
            tt, pp = (f.tb, f.pb) if dr > 0 else (f.ts, f.ps)
            pi, ti, oki = _fill(tt, pp, np.array([m.t0 + i + 1]))
            xt, xp = (f.ts, f.ps) if dr > 0 else (f.tb, f.pb)
            pe, te, oke = _fill(xt, xp, np.array([ts + 60]), maxwait=120)
            if oki[0] and oke[0]:
                rows.append(
                    (
                        i,
                        dr,
                        int(ti[0]),
                        int(te[0]),
                        float(pi[0]),
                        float(pe[0]),
                        dr * (pe[0] - pi[0]) / pi[0] * 1e4,
                    )
                )
    return pd.DataFrame(rows, columns=["i", "dir", "t_in", "t_out", "px_in", "px_out", "pnl"])


# {
#   "責務": {"daily": "取引表から日損益(bp)のSeriesを作る(取引のあった日だけ)"},
#   "引数": {"df": "取引表(t_in, pnl)", "scale": "取引ごとの大きさ(省略で1)"}, "戻り値": {"s": "日損益のSeries"}
# }
def daily(df: pd.DataFrame, scale=None) -> pd.Series:
    if len(df) == 0:
        return pd.Series(dtype=float)
    pnl = df["pnl"].to_numpy() * (1.0 if scale is None else scale)
    return pd.Series(pnl).groupby(_day(df["t_in"].to_numpy())).sum()


# {
#   "責務": {"meta_label": "T15 B0の取引に、その日より前の取引だけで毎日再学習するRidgeの予測を付け、予測>1bpだけ建てる。暖機21日"},
#   "引数": {"df": "B0の取引(特徴つき)"}, "戻り値": {"out": "建てた取引のDataFrame"}
# }
def meta_label(
    df: pd.DataFrame, alpha: float = 10.0, warm: int = 21, thr: float = 1.0
) -> pd.DataFrame:
    if len(df) == 0:
        return df
    df = df.sort_values("t_in").reset_index(drop=True)
    day = _day(df["t_in"].to_numpy())
    hr = df["hour"].to_numpy() / 24 * 2 * np.pi
    X = np.column_stack(
        [
            np.abs(df["z"]),
            np.abs(df["r_bp"]),
            np.log1p(df["vol10"].fillna(0)),
            df["nt"],
            np.sin(hr),
            np.cos(hr),
        ]
    )
    X = np.nan_to_num(X)
    y = df["pnl"].to_numpy()
    days = np.unique(day)
    keep = np.zeros(len(df), bool)
    for k, dd in enumerate(days):
        if k < warm:
            continue
        tr, te = day < dd, day == dd
        if tr.sum() < 30:
            continue
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        A = (X[tr] - mu) / sd
        w = np.linalg.solve(A.T @ A + alpha * np.eye(A.shape[1]), A.T @ (y[tr] - y[tr].mean()))
        pred = ((X[te] - mu) / sd) @ w + y[tr].mean()
        keep[np.where(te)[0][pred > thr]] = True
    return df[keep]


# ---------------------------------------------------------------- 流れ系


# {
#   "責務": {"load_streams": "results/streams の全流れCSV(列 stream,day,pnl_bp,trades)を、日×流れの表(損益・取引数)にする。無い日はNaN"},
#   "引数": {"stream_dir": "流れのフォルダ", "exclude": "除くファイル名の接頭辞(全期間で選んだ流れ=後知恵を含むものを除く時)"},
#   "戻り値": {"(X, N)": "損益と取引数のDataFrame(index=連続した日, columns=流れ名)"},
#   "エラー": {"ValueError": "日の損益が壊れている時"}
# }
def load_streams(
    stream_dir: Path = STREAM_DIR, exclude: tuple = ()
) -> tuple[pd.DataFrame, pd.DataFrame]:
    parts = []
    for f in sorted(stream_dir.glob("*.csv*")):
        if any(f.name.startswith(x) for x in exclude):
            continue
        try:
            d = pd.read_csv(f, usecols=["stream", "day", "pnl_bp", "trades"])
        except ValueError:
            continue
        d["stream"] = f.name.split(".")[0] + "|" + d["stream"].astype(str)
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    # 足すと打ち消し合う壊れた行と欠けた値を逃さないように、行ごとにも確かめる
    check_day_pnl(stream_dir.name, d["stream"], d["day"], d["pnl_bp"])
    g = d.groupby(["day", "stream"])
    pnl = g["pnl_bp"].sum()
    check_day_pnl(
        stream_dir.name,
        pnl.index.get_level_values("stream"),
        pnl.index.get_level_values("day"),
        pnl.to_numpy(),
    )
    X, N = pnl.unstack("stream"), g["trades"].sum().unstack("stream")
    ix = np.arange(X.index.min(), X.index.max() + 1)
    return X.reindex(ix), N.reindex(ix)


# {
#   "責務": {"_stats": "窓内の各流れの統計(稼働日数・平均・t・日勝率・ソルティノ・Wilson下限・直近の稼働)を出す"},
#   "引数": {"W": "窓の日損益(日×流れ、NaN=稼働なし)", "hl": "半減期(日、省略で重みなし)"},
#   "戻り値": {"s": "統計の辞書(配列)"}
# }
def _stats(W: np.ndarray, hl: float | None = None) -> dict:
    A = ~np.isnan(W)
    X0 = np.nan_to_num(W)
    n = A.sum(0)
    age = np.arange(W.shape[0])[::-1][:, None]
    wt = (0.5 ** (age / hl) if hl else np.ones_like(age, float)) * A
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = (X0 * wt).sum(0) / wt.sum(0)
        m0 = X0.sum(0) / n
        sd = np.sqrt(np.maximum((X0**2).sum(0) / n - m0**2, 0))
        t = m0 / (sd / np.sqrt(n))
        win = ((X0 > 0) & A).sum(0) / n
        dn = np.sqrt(((np.minimum(X0, 0) ** 2) * A).sum(0) / n)
        sortino = m0 / dn
    k = ((X0 > 0) & A).sum(0)
    wl = np.array([wilson_lower(int(a), int(b)) if b > 0 else np.nan for a, b in zip(k, n)])
    recent = A[-30:].sum(0)
    return {
        "n": n,
        "mean": mean,
        "m0": m0,
        "t": t,
        "win": win,
        "sortino": sortino,
        "wl": wl,
        "recent": recent,
        "X0": X0,
    }


# {
#   "責務": {"walk_forward": "月ごと(21日)に、直近win日の窓だけで流れの重みを決め、次の21日の日損益を作る(未来を使わない)"},
#   "引数": {"X": "日×流れ(NaN=稼働なし)", "N": "取引数の表(反転の費用用)", "c": "1取引あたりの片道費用bp(反転した流れだけ払う)", "choose": "関数(stats, W)->重みベクトル(符号つき、絶対値の和が1)", "start": "評価の開始位置", "step": "再選択の間隔", "win": "窓"},
#   "戻り値": {"(agg, act)": "日損益の配列と稼働のマスク(開始前はNaN/False)"}
# }
def walk_forward(
    X: np.ndarray,
    choose,
    start: int,
    step: int = 21,
    win: int = 250,
    hl: float | None = None,
    N=None,
    c: float = 0.0,
):
    n = X.shape[0]
    agg, act = np.full(n, np.nan), np.zeros(n, bool)
    X0 = np.nan_to_num(X)
    A = ~np.isnan(X)
    for t0 in range(start, n, step):
        W = X[t0 - win : t0]
        st = _stats(W, hl)
        w = choose(st, W)
        e = min(n, t0 + step)
        agg[t0:e] = X0[t0:e] @ w
        if c and N is not None:  # 反転した流れは、反対売買の費用(往復2×c×取引数)を払う
            agg[t0:e] -= 2 * c * (np.nan_to_num(N[t0:e]) @ np.where(w < 0, -w, 0.0))
        act[t0:e] = (A[t0:e] & (w != 0)).any(1)
    return agg, act


# {
#   "責務": {"_eligible": "稼働60日以上で直近30日に5日以上稼働した流れのマスク"}, "引数": {"st": "統計"}, "戻り値": {"mask": "ブール配列"}
# }
def _eligible(st: dict) -> np.ndarray:
    return (st["n"] >= 60) & (st["recent"] >= 5)


# {
#   "責務": {"_equal": "選んだ流れ(マスク)を等配分(符号つき)の重みベクトルにする"}, "引数": {"mask": "ブール", "sign": "符号(省略で+1)"}, "戻り値": {"w": "重み"}
# }
def _equal(mask: np.ndarray, sign=None) -> np.ndarray:
    w = np.zeros(len(mask))
    if mask.sum():
        w[mask] = (1.0 if sign is None else sign[mask]) / mask.sum()
    return w


# {
#   "責務": {"_top": "目的の値の上位k本(NaNを除く)のマスク"}, "引数": {"score": "値", "ok": "資格のマスク", "k": "本数"}, "戻り値": {"mask": "ブール"}
# }
def _top(score: np.ndarray, ok: np.ndarray, k: int = 10) -> np.ndarray:
    s = np.where(ok & np.isfinite(score), score, -np.inf)
    idx = np.argsort(-s)[:k]
    mask = np.zeros(len(score), bool)
    mask[idx[np.isfinite(s[idx])]] = True
    return mask


# {
#   "責務": {"_rank_mean": "複数の値の順位平均(大きいほど良い)"}, "引数": {"cols": "値の配列のリスト"}, "戻り値": {"r": "順位平均"}
# }
def _rank_mean(cols) -> np.ndarray:
    return np.mean([pd.Series(c).rank(na_option="bottom").to_numpy() for c in cols], axis=0)


# {
#   "責務": {"stream_specs": "S系の仕様ごとの選択関数・後処理を返す(事前登録のとおり)"},
#   "戻り値": {"specs": "{仕様名: ('walk', choose, hl) | ('post', 基準名, 関数)}"}
# }
def stream_specs() -> dict:
    def base(st, W):
        return _equal(_eligible(st))

    def by(key, k=10):
        return lambda st, W: _equal(_top(st[key], _eligible(st), k))

    def s2e(st, W):
        ok = _eligible(st)
        r = _rank_mean([st["m0"], st["win"], st["sortino"], st["wl"]])
        return _equal(_top(r, ok))

    def flip(st, W):
        ok = _eligible(st)
        return _equal(ok, np.where(st["t"] < -2, -1.0, 1.0))

    def dropneg(st, W):
        return _equal(_eligible(st) & (st["t"] >= 0))

    def decorr(st, W):
        ok = _eligible(st)
        pool = np.where(_top(st["m0"], ok, 30))[0]
        if len(pool) < 3:
            return _equal(_top(st["m0"], ok))
        C = np.corrcoef(st["X0"][:, pool].T)
        C = np.nan_to_num(C)
        chosen = [int(np.argmax(st["m0"][pool]))]
        while len(chosen) < min(10, len(pool)):
            rest = [i for i in range(len(pool)) if i not in chosen]
            chosen.append(rest[int(np.argmin([np.abs(C[i, chosen]).mean() for i in rest]))])
        mask = np.zeros(len(ok), bool)
        mask[pool[chosen]] = True
        return _equal(mask)

    def t1(st, W):
        return _equal(_eligible(st) & (st["t"] >= 1))

    def js(st, W):
        ok = _eligible(st)
        m, n, sdv = (
            st["m0"][ok],
            st["n"][ok],
            np.sqrt(
                np.maximum(
                    ((st["X0"][:, ok] - st["m0"][ok]) ** 2).sum(0) / np.maximum(st["n"][ok], 1), 0
                )
            ),
        )
        k = ok.sum()
        if k < 5:
            return _equal(ok)
        g = m.mean()
        se2 = (sdv**2 / n).mean()
        c = max(0.0, 1 - (k - 3) * se2 / max(((m - g) ** 2).sum(), 1e-12))
        sh = np.maximum(g + c * (m - g), 0)
        w = np.zeros(len(ok))
        w[ok] = sh / sh.sum() if sh.sum() > 0 else 1.0 / k
        return w

    sp = {
        "BASE": ("walk", base, None),
        "S1a": ("walk", flip, None),
        "S1b": ("walk", dropneg, None),
        "S1c1": ("walk", flip, None, 1.0),
        "S1c5": ("walk", flip, None, 5.0),
        "S2a": ("walk", by("m0"), None),
        "S2b": ("walk", by("win"), None),
        "S2c": ("walk", by("sortino"), None),
        "S2d": ("walk", by("wl"), None),
        "S2e": ("walk", s2e, None),
        "S3hl30": ("walk", by("mean"), 30),
        "S3hl90": ("walk", by("mean"), 90),
        "S3hl180": ("walk", by("mean"), 180),
        "S3hl365": ("walk", by("mean"), 365),
        "S4": ("walk", decorr, None),
        "S7": ("walk", t1, None),
        "S8": ("walk", js, None),
    }
    return sp


# {
#   "責務": {"stream_all": "S系の全仕様を計算して、日損益(Series)の辞書を返す。S5・S6・S11はS2aの後処理"},
#   "引数": {"X": "損益の表", "N": "取引数の表"}, "戻り値": {"series": "{仕様名: (日損益Series, 稼働マスクSeries)}"}
# }
def stream_all(X: pd.DataFrame, N: pd.DataFrame | None = None) -> dict:
    days = X.index.to_numpy()
    M = X.to_numpy()
    start = 600
    res = {}
    Nm = None if N is None else N.to_numpy()
    for name, spec in stream_specs().items():
        fn, hl, c = spec[1], spec[2], (spec[3] if len(spec) > 3 else 0.0)
        agg, act = walk_forward(M, fn, start, hl=hl, N=Nm, c=c)
        res[name] = (pd.Series(agg, index=days), pd.Series(act, index=days))
    a, act = res["S2a"]
    v = a.to_numpy()
    prev1 = np.r_[np.nan, v[:-1]]
    prev5 = pd.Series(np.nan_to_num(v)).rolling(5).mean().shift(1).to_numpy()
    res["S5a"] = (pd.Series(np.where(prev1 < 0, 0.0, v), index=days), act & ~(prev1 < 0))
    res["S5b"] = (pd.Series(np.where(prev5 < 0, 0.0, v), index=days), act & ~(prev5 < 0))
    both = (prev1 < 0) & (np.r_[np.nan, np.nan, v[:-2]] < 0)
    res["S6"] = (pd.Series(np.where(both, v * 0.5, v), index=days), act)
    dow = (days + 4) % 7
    gate = np.zeros(len(v), bool)
    for i in range(start + 250, len(v)):
        w = slice(i - 250, i)
        same = (dow[w] == dow[i]) & np.asarray(act[w])
        if same.sum() >= 10 and np.nanmean(v[w][same]) < 0:
            gate[i] = True
    res["S11"] = (pd.Series(np.where(gate, 0.0, v), index=days), act & ~gate)
    return res


# {
#   "責務": {"stream_metrics": "流れ系の仕様を、評価期間(暖機の後)の日損益で複数の指標・窓に並べ、基準との日差のp値も付ける"},
#   "引数": {"res": "stream_all の結果", "base": "基準の仕様名"}, "戻り値": {"m": "{仕様名: 窓ごとの指標}"}
# }
def stream_metrics(res: dict, base: str = "BASE", first: int | None = None) -> dict:
    out = {}
    b, _ = res[base]
    ok = b.notna()
    for name, (s, act) in res.items():
        use = s.notna() & act
        series = s[use]
        if first is not None:
            series = series[series.index >= first]
        m = windows(series, 0)
        diff = (s[ok].fillna(0) - b[ok].fillna(0)).iloc[1:]
        m["all"]["p_vs_base"] = one_sided_p(list(diff.to_numpy())) if name != base else float("nan")
        if (
            "S2a" in res
        ):  # 基準が負の流れの全体だと比較が易しすぎるので、S2a(上位10本)との日差も出す
            d2 = (s[ok].fillna(0) - res["S2a"][0][ok].fillna(0)).iloc[1:]
            m["all"]["p_vs_s2a"] = (
                one_sided_p(list(d2.to_numpy())) if name != "S2a" else float("nan")
            )
        out[name] = m
    return out


# ---------------------------------------------------------------- 試験への結びつけ

_TICK_CACHE: dict = {}
_STREAM_CACHE: dict = {}


# {
#   "責務": {"_ticks": "ティック系の取引表を1度だけ計算して使い回す"}, "戻り値": {"(T, info)": "取引表の辞書と約定率"}
# }
def _ticks():
    if "v" not in _TICK_CACHE:
        _TICK_CACHE["v"] = tick_all()
    return _TICK_CACHE["v"]


# {
#   "責務": {"_streams": "S系の結果を1度だけ計算して使い回す"}, "戻り値": {"res": "stream_all の結果"}
# }
def _streams():
    if "v" not in _STREAM_CACHE:
        X, N = load_streams(exclude=ACAUSAL)
        _STREAM_CACHE["v"] = stream_all(X, N)
    return _STREAM_CACHE["v"]


# {
#   "責務": {"_streams_all": "感度の確認: 全期間で選んだ流れ(後知恵を含む)も入れた全流れでの結果"}, "戻り値": {"res": "stream_all の結果"}
# }
def _streams_all():
    if "u" not in _STREAM_CACHE:
        X, N = load_streams()
        _STREAM_CACHE["u"] = stream_all(X, N)
    return _STREAM_CACHE["u"]


# {
#   "責務": {"_pack": "指標の辞書を、要約の1行と、検定の対象(p値)つきの記録にまとめる"},
#   "引数": {"exp": "試験番号", "specs": "{仕様名: 窓ごとの指標}", "data": "データ量", "extra": "追加の情報"},
#   "戻り値": {"rec": "追記する記録(exp, date は呼び出し側)"}
# }
def _pack(exp: str, specs: dict, data: dict, extra: dict | None = None) -> dict:
    lines = []
    for k, w in specs.items():
        a = w["all"]
        if a.get("days", 0):
            lines.append(
                f"{k}: 日{a['days']}・取引{a.get('trades', 0)}・日平均{a['mean_day_bp']:+.1f}bp・日勝率{a['win'] * 100:.0f}%(下限{a['win_lo'] * 100:.0f})・p={a['p']:.3f}"
            )
    return {
        "data": data,
        "metrics": specs,
        "summary": " / ".join(lines)[:1500],
        "extra": extra or {},
    }


# {
#   "責務": {"_tick_exp": "T系の1試験の指標を作る。接頭辞が一致する仕様と、比較用のB0を並べる"},
#   "引数": {"exp": "試験番号", "prefixes": "仕様名の接頭辞", "days": "manifest_days", "slast": "流れの最大日", "scale": "大きさの関数(省略可)"},
#   "戻り値": {"rec": "記録"}
# }
def _tick_exp(exp, prefixes, days, slast, with_base=True):
    T, info = _ticks()
    specs = {}
    keys = [k for k in T if any(k.startswith(p) for p in prefixes)]
    if with_base:
        keys = ["B0:" + s for s in FOLLOWERS] + keys
    for k in sorted(set(keys)):
        specs[k] = windows(daily(T[k]), len(T[k]))
    extra = {
        k: {**v, "rate": v["fill"] / v["req"] if v["req"] else None}
        for k, v in info.items()
        if any(k.startswith(p) for p in prefixes)
    }
    return _pack(exp, specs, data_state("T", days, slast), extra)


for _e, _p in (
    ("T1", ("T1:",)),
    ("T2", ("T2:",)),
    ("T3", ("T3:",)),
    ("T4", ("T4:",)),
    ("T5", ("T5:",)),
    ("T6", ("T6:",)),
    ("T7", ("T7:",)),
    ("T8", ("T8:",)),
    ("T11", ("T11:",)),
    ("T12", ("T12a:", "T12b:")),
    ("T13", ("T13a:", "T13b:")),
    ("T16", ("T16:",)),
    ("T17", ("T17:",)),
    ("T18", ("T18:",)),
    ("T19", ("T19:",)),
):
    retest(_e)(lambda pre, days, slast, _e=_e, _p=_p: _tick_exp(_e, _p, days, slast))


# {
#   "責務": {"_t9": "T9 利確と、zで大きさを変えた日損益"}, "引数": {"pre": "事前登録", "days": "manifest_days", "slast": "流れの最大日"}, "戻り値": {"rec": "記録"}
# }
@retest("T9")
def _t9(pre, days, slast):
    T, _ = _ticks()
    specs = {}
    for s in FOLLOWERS:
        b = T[f"B0:{s}"]
        specs[f"B0:{s}"] = windows(daily(b), len(b))
        specs[f"T9:{s}:tp"] = windows(daily(T[f"T9:{s}:tp"]), len(T[f"T9:{s}:tp"]))
        sc = np.minimum(np.abs(b["z"].to_numpy()) / 3, 3)
        specs[f"T9:{s}:sizez"] = windows(daily(b, sc), len(b))
    return _pack("T9", specs, data_state("T", days, slast))


# {
#   "責務": {"_port": "B0の日損益を銘柄間で等配分で合算する(同時建玉の制限つきも)"},
#   "引数": {"syms": "銘柄", "limit": "同じ向きの同時建玉の上限(省略で無制限)"}, "戻り値": {"(s, n)": "日損益と取引数"}
# }
def _port(syms, limit=None):
    T, _ = _ticks()
    dfs = []
    for s in syms:
        b = T[f"B0:{s}"][["t_in", "t_out", "dir", "pnl"]].copy()
        b["sym"] = s
        dfs.append(b)
    d = pd.concat(dfs).sort_values("t_in").reset_index(drop=True)
    if limit:
        keep, openp = [], []
        for r in d.itertuples():
            openp = [(to, dr) for to, dr in openp if to > r.t_in]
            if sum(1 for _, dr in openp if dr == r.dir) < limit:
                keep.append(True)
                openp.append((r.t_out, r.dir))
            else:
                keep.append(False)
        d = d[np.array(keep)]
    d["pnl"] = d["pnl"] / len(syms)
    return d


# {
#   "責務": {"_t10": "T10 銘柄の合算(4銘柄・ETH/DOGE/XRP・同じ向きの同時建玉を2まで)"}, "戻り値": {"rec": "記録"}
# }
@retest("T10")
def _t10(pre, days, slast):
    specs = {}
    for nm, syms, lim in (
        ("a:all4", FOLLOWERS, None),
        ("b:eth_doge_xrp", ("ETH", "DOGE", "XRP"), None),
        ("c:all4_conc2", FOLLOWERS, 2),
    ):
        d = _port(syms, lim)
        specs[f"T10{nm}"] = windows(daily(d), len(d))
    return _pack("T10", specs, data_state("T", days, slast))


# {
#   "責務": {"_t14": "T14 日の累計での止め(利益確定・損失上限・縮小)"}, "戻り値": {"rec": "記録"}
# }
@retest("T14")
def _t14(pre, days, slast):
    d = _port(FOLLOWERS)
    d["day"] = _day(d["t_in"].to_numpy())
    res = {}
    for nm in ("a:stop_plus30", "b:stop_minus30", "c:third_after_plus30", "ref:none"):
        out = {}
        for day, g in d.groupby("day"):
            cum, tot = 0.0, 0.0
            for r in g.sort_values("t_in").itertuples():
                if nm.startswith("a") and cum >= 30:
                    break
                if nm.startswith("b") and cum <= -30:
                    break
                sz = 1 / 3 if (nm.startswith("c") and cum >= 30) else 1.0
                tot += r.pnl * sz
                cum += r.pnl * sz
            out[day] = tot
        res[f"T14{nm}"] = windows(pd.Series(out), len(d))
    return _pack("T14", res, data_state("T", days, slast))


# {
#   "責務": {"_t15": "T15 メタラベル(日ごとに再学習のRidgeで、予測>1bpだけ建てる)と、B0との比較"}, "戻り値": {"rec": "記録"}
# }
@retest("T15")
def _t15(pre, days, slast):
    T, _ = _ticks()
    specs = {}
    for s in FOLLOWERS:
        b = T[f"B0:{s}"]
        specs[f"B0:{s}"] = windows(daily(b), len(b))
        keep = meta_label(b)
        specs[f"T15:{s}:ridge"] = windows(daily(keep), len(keep))
    return _pack("T15", specs, data_state("T", days, slast))


# {
#   "責務": {"_s_exp": "S系の1試験: 接頭辞の仕様と基準(BASE・S2a)を並べる"},
#   "引数": {"exp": "試験番号", "names": "仕様名のリスト", "days": "manifest_days", "slast": "流れの最大日"}, "戻り値": {"rec": "記録"}
# }
def _s_exp(exp, names, days, slast):
    res = _streams()
    m = stream_metrics(res)
    sel = {k: m[k] for k in ["BASE", "S2a"] + list(names) if k in m}
    if exp in ("S1", "S2"):  # 感度: 後知恵を含む流れも入れた全流れ
        mu = stream_metrics(_streams_all())
        for k in ("BASE", "S1a", "S2a"):
            sel["Uall:" + k] = mu[k]
    return _pack(exp, sel, data_state("S", days, slast))


for _e, _n in (
    ("S1", ("S1a", "S1b", "S1c1", "S1c5")),
    ("S2", ("S2b", "S2c", "S2d", "S2e")),
    ("S3", ("S3hl30", "S3hl90", "S3hl180", "S3hl365")),
    ("S4", ("S4",)),
    ("S5", ("S5a", "S5b")),
    ("S6", ("S6",)),
    ("S7", ("S7",)),
    ("S8", ("S8",)),
    ("S11", ("S11",)),
):
    retest(_e)(lambda pre, days, slast, _e=_e, _n=_n: _s_exp(_e, _n, days, slast))


# {
#   "責務": {"_s9": "S9(記述のみ) S2aの日損益にStudent-tを当てはめ、理論の日勝率と、日勝率80%に必要な独立本数の見積りを出す"}, "戻り値": {"rec": "記録"}
# }
@retest("S9")
def _s9(pre, days, slast):
    s, act = _streams()["S2a"]
    x = s[act & s.notna()].to_numpy()
    try:
        from scipy import stats

        df, loc, sc = stats.t.fit(x)
        theory = float(1 - stats.t.cdf(0, df, loc, sc))
    except Exception:
        df, theory = float("nan"), float("nan")
    sharpe = x.mean() / x.std(ddof=1)
    need = float((0.84 / sharpe) ** 2) if sharpe > 0 else float("inf")
    ex = {
        "days": len(x),
        "actual_win": float((x > 0).mean()),
        "t_df": float(df),
        "t_theory_win": theory,
        "daily_sharpe": float(sharpe),
        "streams_needed_for_sharpe_0_84_if_independent": need,
    }
    return {
        "data": data_state("S", days, slast),
        "metrics": {},
        "summary": "記述: " + ", ".join(f"{k}={v:.3g}" for k, v in ex.items()),
        "extra": ex,
    }


# {
#   "責務": {"_s12": "S12 先行遅行(T10aの4銘柄合算)を流れとしてS2aに足し、2025-01〜05の日勝率の変化を測る"}, "戻り値": {"rec": "記録"}
# }
@retest("S12")
def _s12(pre, days, slast):
    res = _streams()
    s2a, act = res["S2a"]
    d = _port(FOLLOWERS)
    tick = daily(d)
    lo, hi = 20089, 20239
    idx = [i for i in s2a.index if lo <= i <= hi]
    base = s2a.reindex(idx).fillna(0)
    k = 10
    comb = (base * k + tick.reindex(idx).fillna(0)) / (k + 1)
    ab = act.reindex(idx).fillna(False) | tick.reindex(idx).notna()
    specs = {
        "S2a_alone": windows(base[ab], 0),
        "S2a+leadlag_equal": windows(comb[ab], 0),
        "leadlag_alone": windows(tick.reindex(idx).dropna(), len(d)),
    }
    return _pack("S12", specs, data_state("T", days, slast))


# {
#   "責務": {"_nb1": "NB1(記述のみ) 新しい他の手法の234流れの集計(results/new_methods/summary.csv)を読み、試した数・日シャープ0.1以上の数・q<0.1の数・最大の日シャープを記録する"},
#   "戻り値": {"rec": "記録"},
#   "エラー": "集計のcsvが無い時は空の記録を返す"
# }
@retest("NB1")
def _nb1(pre, days, slast):
    p = ROOT / "results" / "new_methods" / "summary.csv"
    if not p.exists():
        return {
            "data": data_state("S", days, slast),
            "metrics": {},
            "summary": "集計なし",
            "extra": {},
        }
    s = pd.read_csv(p)
    ex = {
        "streams": len(s),
        "sharpe_ge_0_1": int((s.sharpe >= 0.1).sum()),
        "q_lt_0_1": int((s.q_bh < 0.1).sum()),
        "max_sharpe": float(s.sharpe.max()),
    }
    return {
        "data": data_state("S", days, slast),
        "metrics": {},
        "summary": "記述: " + ", ".join(f"{k}={v:.3g}" for k, v in ex.items()),
        "extra": ex,
    }


# {
#   "責務": {"_nc1": "NC1(記述のみ) 新しい他の手法・第2弾の流れの集計(results/new_methods_c/summary.csv)を読み、試した数・日シャープ0.1以上の数・q<0.1の数・最大の日シャープを記録する"},
#   "戻り値": {"rec": "記録"},
#   "エラー": "集計のcsvが無い時は空の記録を返す"
# }
@retest("NC1")
def _nc1(pre, days, slast):
    p = ROOT / "results" / "new_methods_c" / "summary.csv"
    if not p.exists():
        return {
            "data": data_state("S", days, slast),
            "metrics": {},
            "summary": "集計なし",
            "extra": {},
        }
    s = pd.read_csv(p)
    ex = {
        "streams": len(s),
        "sharpe_ge_0_1": int((s.sharpe >= 0.1).sum()),
        "q_lt_0_1": int((s.q_bh < 0.1).sum()),
        "max_sharpe": float(s.sharpe.max()),
    }
    return {
        "data": data_state("S", days, slast),
        "metrics": {},
        "summary": "記述: " + ", ".join(f"{k}={v:.3g}" for k, v in ex.items()),
        "extra": ex,
    }
