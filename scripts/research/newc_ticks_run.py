# ruff: noqa: E501
"""第2弾: 新しく集めた約定(Bybit・OKX・bitbank)と、GMO・既存の1秒集計から、1秒格子の流れを作る。

使い方: nice -n 10 .venv/bin/python scripts/research/newc_ticks_run.py [xl flow rev ...]
族: xl(他の取引所との価格差の遅れ、USDT系は米ドル円換算の有無も)、flow(他の取引所の買い売りの偏りの順張り/逆張り)、rev(GMO自身の短期逆張り: 成行とメイカー、静かな日の判定にDeribit DVOL)。
費用: GMOのレバレッジ手数料(BTC/ETH/XRP=0、SOL/DOGE=片道3bp)のみ引く。買い売りの側の約定価格で入り出るので、スプレッドは二重に引かない。
出力: results/streams/newC_<族>.csv.gz (day,stream,group,pnl_bp,trades)
"""

from __future__ import annotations

import os
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.analysis.new_methods import daily_stream
from fx_trader.analysis.new_methods_c import (
    cross_events,
    dense_from_sparse,
    ffill,
    maker_trades,
    next_valid,
    rolling_mean,
    rolling_sum,
    sided_trades,
)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "streams"
NEWC = ROOT / "data" / "newC"
TICKS = ROOT / "data" / "ticks1s"
DB = ROOT / "data" / "fx_trader.sqlite3"
SMALL = NEWC / "small"
Y0 = int(pd.Timestamp("2025-01-01", tz="UTC").timestamp())
Y1 = int(pd.Timestamp("2025-12-01", tz="UTC").timestamp())
CHUNK = 122 * 86400
R2 = (
    os.environ.get("NEWC_R2") == "1"
)  # 第2ラウンド: 閾値と保有を大きくした追加の格子(第1ラウンドの結果を見て事後に足したもの)
R2S = "r2" if R2 else ""
XL_TH, XL_HOLD = ((12.0, 16.0), (300, 900)) if R2 else ((4.0, 8.0), (30, 120, 300))
FL_TH, FL_HOLD = ((0.95,), (300, 900)) if R2 else ((0.85,), (60, 300))
# 資産 -> (GMOの銘柄, 片道手数料bp, Bybit, OKX, bitbank)
ASSETS = {
    "BTC": ("BTC_JPY", 0.0, "BTCUSDT", "BTC-USDT-SWAP", "btc_jpy"),
    "ETH": ("ETH_JPY", 0.0, "ETHUSDT", "ETH-USDT-SWAP", "eth_jpy"),
    "XRP": ("XRP_JPY", 0.0, "XRPUSDT", None, "xrp_jpy"),
    "SOL": ("SOL_JPY", 3.0, "SOLUSDT", None, "sol_jpy"),
    "DOGE": ("DOGE_JPY", 3.0, "DOGEUSDT", None, "doge_jpy"),
}


# {
#   "責務": {"load_sparse": "月ごとの疎な約定集計(npz)を連結して返す"},
#   "引数": {"folder": "data下のフォルダ名"},
#   "戻り値": {"d": "キーごとに連結した辞書。無ければNone"}
# }
def load_sparse(root: Path, folder: str):
    fs = sorted((root / folder).glob("*.npz"))
    if not fs:
        return None
    parts = [dict(np.load(f)) for f in fs]
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    o = np.argsort(d["t"], kind="stable")
    return {k: v[o] for k, v in d.items()}


# {
#   "責務": {"gmo_dense": "GMOレバレッジの1秒集計を、期間の密な格子に載せ、約定の側の次の価格・指値の近似・損益計算の部品を返す"},
#   "引数": {"sp": "load_sparseの結果", "t0": "格子の開始(unix秒)", "n": "長さ(秒)"},
#   "戻り値": {"g": "bi,bp,si,sp(次の買い手主導・売り手主導の約定の位置と価格), mid(最後の価格のffill), bid,ask,sell_min,buy_max, buy_qty,sell_qty"}
# }
def gmo_dense(sp, t0: int, n: int) -> dict:
    t = sp["t"]
    lo, hi = np.searchsorted(t, [t0, t0 + n])
    tt = t[lo:hi]
    f = lambda k: dense_from_sparse(tt, sp[k][lo:hi], t0, n)  # noqa: E731
    bf, bl, sf, sl = f("buy_first"), f("buy_last"), f("sell_first"), f("sell_last")
    bi, bp = next_valid(bf)
    si, spx = next_valid(sf)
    last = np.where(
        np.isfinite(bl) & np.isfinite(sl), (bl + sl) / 2, np.where(np.isfinite(bl), bl, sl)
    )
    return {
        "bi": bi,
        "bp": bp,
        "si": si,
        "sp": spx,
        "mid": ffill(last),
        "bid": ffill(sl),
        "ask": ffill(bl),
        "sell_min": np.fmin(sf, sl),
        "buy_max": np.fmax(bf, bl),
        "buy_qty": dense_from_sparse(tt, sp["buy_qty"][lo:hi], t0, n, 0.0),
        "sell_qty": dense_from_sparse(tt, sp["sell_qty"][lo:hi], t0, n, 0.0),
        "n": dense_from_sparse(tt, sp["buy_n"][lo:hi] + sp["sell_n"][lo:hi], t0, n, 0.0),
    }


# {
#   "責務": {"src_dense": "他の取引所の約定集計を密な格子に載せ、最後の価格(ffill)・買い売りの数量・件数を返す"},
#   "引数": {"sp": "load_sparseの結果", "t0": "開始(unix秒)", "n": "長さ(秒)"},
#   "戻り値": {"s": "last, buy_qty, sell_qty, n"}
# }
def src_dense(sp, t0: int, n: int) -> dict:
    t = sp["t"]
    lo, hi = np.searchsorted(t, [t0, t0 + n])
    tt = t[lo:hi]
    return {
        "last": ffill(dense_from_sparse(tt, sp["last"][lo:hi], t0, n)),
        "buy_qty": dense_from_sparse(tt, sp["buy_qty"][lo:hi], t0, n, 0.0),
        "sell_qty": dense_from_sparse(tt, sp["sell_qty"][lo:hi], t0, n, 0.0),
        "n": dense_from_sparse(tt, sp["n"][lo:hi], t0, n, 0.0),
    }


# {
#   "責務": {"usdjpy_dense": "FXCMの米ドル円(bid/askの中値)の1分足を、1秒格子にffillして返す(換算用)"},
#   "戻り値": {"arr": "米ドル円(期間外はNaN)"}
# }
def usdjpy_dense(t0: int, n: int) -> np.ndarray:
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    q = "select start_ms/60000 m, cast(close as real) c from bars where source='%s' and symbol='USD_JPY' and price_type='%s' and start_ms>=? and start_ms<?"
    par = ((t0 - 7 * 86400) * 1000, (t0 + n) * 1000)
    parts = []
    for src in ("fxcm", "gmo_fx"):  # FXCMを優先し、欠けた分をGMO外貨で補う
        a = pd.read_sql_query(q % (src, "bid"), con, params=par).set_index("m")["c"]
        b = pd.read_sql_query(q % (src, "ask"), con, params=par).set_index("m")["c"]
        parts.append(((a + b) / 2).dropna())
    con.close()
    mid = parts[0].combine_first(parts[1]).sort_index()
    mins = (
        t0 + np.arange(n)
    ) // 60 - 1  # 1分足の終値は足が閉じた後(次の分)から使う(未来を使わない)
    s = mid.reindex(np.arange(mins[0] - 7 * 1440, mins[-1] + 1)).ffill()
    return s.reindex(mins).to_numpy()


# {
#   "責務": {"dvol_quiet": "Deribit DVOL(1時間足)から『その時点で静かな日か』を、その時点までのデータだけで判定した1秒格子を返す(DVOLが直前30日の中央値より低ければ静か)"},
#   "引数": {"cur": "BTCまたはETH", "t0": "開始(unix秒)", "n": "長さ(秒)"},
#   "戻り値": {"quiet": "静かなら1.0、そうでなければ0.0、不明はNaNの配列"},
#   "補足": "1時間足の値は足の終わり(開始+1時間)から使う。未来を使わない"
# }
def dvol_quiet(cur: str, t0: int, n: int) -> np.ndarray:
    df = pd.read_csv(SMALL / f"deribit_dvol_{cur}_1h.csv.gz").sort_values("ts_ms")
    c = df["c"].to_numpy(dtype=float)
    med = pd.Series(c).rolling(720, min_periods=240).median().shift(1).to_numpy()
    q = np.where(np.isfinite(med), (c < med).astype(float), np.nan)
    avail = df["ts_ms"].to_numpy() // 1000 + 3600
    i = np.searchsorted(avail, t0 + np.arange(n), side="right") - 1
    out = np.where(i >= 0, q[np.clip(i, 0, None)], np.nan)
    return out


def _emit(rows, name, group, t0, ent, pnl, fee_rt):
    if len(ent):
        rows.append(daily_stream((t0 + ent) * 1000, pnl, fee_rt, name, group))


def _events(dev, theta):
    up = cross_events(dev > theta)
    dn = cross_events(dev < -theta)
    idx = np.concatenate([up, dn])
    dr = np.concatenate([np.ones(len(up)), -np.ones(len(dn))])
    o = np.argsort(idx, kind="stable")
    return idx[o], dr[o]


# {
#   "責務": {"fam_xl": "他の取引所との価格差の偏差(米ドル円換算の有無・窓L)が閾値を超えたら、GMOがその方向へ追いつくとして入る(取引所間の遅れ)"},
#   "引数": {"gmo": "GMOの密な格子", "src": "他の取引所の密な格子", "usd": "米ドル円の格子またはNone", "fee_rt": "往復手数料bp", "tag": "名前の前半", "grp": "仲間", "t0": "開始秒", "rows": "出力"},
#   "副作用": {"rows": "流れの表を追加"}
# }
def fam_xl(gmo, src, usd, fee_rt, tag, grp, t0, rows):
    ok = np.isfinite(gmo["mid"]) & np.isfinite(src["last"])
    base = np.log(src["last"]) - np.log(gmo["mid"])
    variants = [("", base)]
    if usd is not None:
        variants.append(("fx", base + np.log(usd)))
    for vn, x in variants:
        x = np.where(ok, x, np.nan)
        xf = ffill(x)
        xf = np.where(np.isfinite(xf), xf, 0.0)
        for L in (60, 600, 3600):
            dev = (xf - rolling_mean(xf, L)) * 1e4
            dev[:L] = 0.0
            dev = np.where(ok, dev, 0.0)
            for th in XL_TH:
                idx, dr = _events(dev, th)
                for hold in XL_HOLD:
                    ent, pnl = sided_trades(
                        idx, dr, gmo["bi"], gmo["bp"], gmo["si"], gmo["sp"], hold, 1, 10
                    )
                    _emit(
                        rows, f"xl{R2S}_{tag}{vn}_L{L}_th{th:g}_h{hold}", grp, t0, ent, pnl, fee_rt
                    )


# {
#   "責務": {"fam_flow": "取引所の買い手主導・売り手主導の数量の偏り(直近w秒)が極端な時に、順張りまたは逆張りでGMOに入る"},
#   "引数": {"gmo": "GMO", "flow": "偏りを測る取引所の密な格子(買い売り数量と件数)", "fee_rt": "往復手数料", "tag": "名前", "grp": "仲間", "t0": "開始秒", "rows": "出力"}
# }
def fam_flow(gmo, flow, fee_rt, tag, grp, t0, rows):
    for w in (60, 300):
        b, s, nn = (
            rolling_sum(flow["buy_qty"], w),
            rolling_sum(flow["sell_qty"], w),
            rolling_sum(flow["n"], w),
        )
        imb = np.where(b + s > 0, (b - s) / np.maximum(b + s, 1e-12), 0.0)
        imb = np.where(nn >= (40 if w == 60 else 150), imb, 0.0)
        for th in FL_TH:
            idx, dr = _events(imb, th)
            for mode, sg in (("trend", 1.0), ("contra", -1.0)):
                for hold in FL_HOLD:
                    ent, pnl = sided_trades(
                        idx, dr * sg, gmo["bi"], gmo["bp"], gmo["si"], gmo["sp"], hold, 1, 10
                    )
                    _emit(rows, f"flow{R2S}_{tag}_w{w}_{mode}_h{hold}", grp, t0, ent, pnl, fee_rt)


# {
#   "責務": {"fam_rev": "GMO自身の短期の行き過ぎ(直近60秒の動きが閾値超)の逆張り。成行と、指値(メイカー: 価格が指値を厳密にまたいだ時だけ約定)の2種。静かな日(DVOLが直前30日の中央値未満)だけの版も作る"},
#   "引数": {"gmo": "GMO", "quiet": "静かな日の格子(1/0/NaN)", "fee_rt": "往復手数料", "tag": "名前", "grp": "仲間", "t0": "開始秒", "rows": "出力"}
# }
def fam_rev(gmo, quiet, fee_rt, tag, grp, t0, rows):
    mid = np.where(np.isfinite(gmo["mid"]), gmo["mid"], 1.0)
    r60 = np.zeros(len(mid))
    r60[60:] = (np.log(mid[60:]) - np.log(mid[:-60])) * 1e4
    for th in (6.0, 12.0):
        for qn, qm in (("all", None), ("quiet", quiet == 1.0)):
            c_dn, c_up = r60 < -th, r60 > th
            if qm is not None:
                c_dn, c_up = c_dn & qm, c_up & qm
            up, dn = cross_events(c_up, 30), cross_events(c_dn, 30)
            idx = np.concatenate([dn, up])
            dr = np.concatenate([np.ones(len(dn)), -np.ones(len(up))])
            o = np.argsort(idx, kind="stable")
            idx, dr = idx[o], dr[o]
            for hold in (60, 300):
                ent, pnl = sided_trades(
                    idx, dr, gmo["bi"], gmo["bp"], gmo["si"], gmo["sp"], hold, 1, 10
                )
                _emit(rows, f"rev_{tag}_taker_{qn}_th{th:g}_h{hold}", grp, t0, ent, pnl, fee_rt)
                ent, pnl = maker_trades(
                    idx,
                    dr,
                    gmo["bid"],
                    gmo["ask"],
                    gmo["sell_min"],
                    gmo["buy_max"],
                    gmo["bi"],
                    gmo["bp"],
                    gmo["si"],
                    gmo["sp"],
                    hold,
                    30,
                    10,
                )
                _emit(
                    rows,
                    f"rev_{tag}_maker_{qn}_th{th:g}_h{hold}",
                    grp,
                    t0,
                    ent,
                    pnl,
                    fee_rt / 2 * 1.0,
                )


def main() -> None:
    fams = sys.argv[1:] or ["xl", "flow", "rev"]
    rows: dict[str, list] = {f: [] for f in fams}
    only = os.environ.get("NEWC_ASSETS")
    tmp = NEWC / ("tmp2" if R2 else "tmp")
    tmp.mkdir(exist_ok=True)
    for a, (gs, fee, by, ok, bb) in ASSETS.items():
        if only and a not in only.split(","):
            continue
        if all((tmp / f"{f}_{a}.pkl").exists() for f in fams):
            continue  # 資産ごとに保存して再開できる
        gsp = load_sparse(TICKS, f"gmo_{gs}")
        srcs = {}
        for nm, folder in (
            ("bybit", f"bybit_{by}"),
            ("okx", f"okx_{ok}" if ok else None),
            ("bitbank", f"bitbank_{bb}"),
        ):
            if folder and (NEWC / folder).exists():
                srcs[nm] = load_sparse(NEWC, folder)
        print(a, "出所", list(srcs), flush=True)
        part: dict[str, list] = {f: [] for f in fams}
        for t0 in range(Y0, Y1, CHUNK):
            n = min(CHUNK, Y1 - t0)
            gmo = gmo_dense(gsp, t0, n)
            usd = usdjpy_dense(t0, n) if "xl" in fams else None
            quiet = dvol_quiet("ETH" if a == "ETH" else "BTC", t0, n) if "rev" in fams else None
            for nm, sp in srcs.items():
                sd = src_dense(sp, t0, n)
                fee_rt = fee * 2
                if "xl" in fams:
                    fam_xl(
                        gmo,
                        sd,
                        usd if nm != "bitbank" else None,
                        fee_rt,
                        f"{a}_{nm}",
                        f"xl_{nm}_{a}",
                        t0,
                        part["xl"],
                    )
                if "flow" in fams:
                    fam_flow(gmo, sd, fee_rt, f"{a}_{nm}", f"flow_{nm}_{a}", t0, part["flow"])
                del sd
            if "flow" in fams:
                fam_flow(gmo, gmo, fee * 2, f"{a}_gmo", f"flow_gmo_{a}", t0, part["flow"])
            if "rev" in fams:
                fam_rev(gmo, quiet, fee * 2, a, f"rev_{a}", t0, part["rev"])
            print(a, t0, "done", flush=True)
        for f in fams:
            pd.concat(part[f], ignore_index=True).to_pickle(tmp / f"{f}_{a}.pkl") if part[
                f
            ] else None
    for f in fams:
        rows[f] = [pd.read_pickle(p) for p in sorted((tmp).glob(f"{f}_*.pkl"))]
    for f, rs in rows.items():
        if not rs:
            continue
        df = pd.concat(rs, ignore_index=True)
        df = df.groupby(["day", "stream", "group"], as_index=False).agg(
            pnl_bp=("pnl_bp", "sum"), trades=("trades", "sum")
        )
        df["pnl_bp"] = df["pnl_bp"].round(4)
        df.to_csv(OUT / f"newC_{f}{'2' if R2 else ''}.csv.gz", index=False)
        print("保存", f, df["stream"].nunique(), "流れ", len(df), "行", flush=True)


if __name__ == "__main__":
    main()
