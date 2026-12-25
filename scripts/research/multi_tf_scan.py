"""多時間足・多表現の関係探索(段階1)。

設計書: docs/features/multi-timeframe-relations.md
1分足を正本に上の足へ集約し、値の持ち方(対数の変化・2値・3値・7値)ごとに
「今の状態→次の状態」の遷移表と相互情報量を出す。帰無は次の状態の並べ替え
(同じ行和・列和の表の抽出と同値)。全セルを1つの族として BH(5%)で補正し、
発見期間で有意かつ確認期間で同じ向き・有意なものを合格とする。
費用の後の円は、状態→次の足の向きの単純な規則でJSONのunits内のruleに出す(判定には使わない。HTMLには出さない)。
"""

import argparse
import datetime as dt
import html
import json
import math
import sqlite3
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import random_table

from fx_trader.costs.canonical import STUDY_ROUNDTRIP_BP

FRAMES = {"1m": 1, "5m": 5, "15m": 15, "1h": 60, "4h": 240, "1d": 1440}
# 日の足は日本時間の日付で区切る(UTCからの+9時間)。ほかはUTCで揃える
DAY_OFFSET_MIN = 540
REPS = ("logret", "bin2", "bin3", "bin7")
MIN_CELL = 30  # 1セルの遷移がこれ未満なら「参考」
JUDGE_SHARE = 0.8  # 遷移のこの割合以上が30件以上のセルに入る単位だけを判定に使う
COST_BP = STUDY_ROUNDTRIP_BP  # 往復の費用(bp)。段階1の見積りで、実際のスプレッド・手数料ではない
RULE_CAPITAL_YEN = 100000  # 元手(円)。倍率1倍
SIGMA_WINDOW = 50
SIGMA_MIN = 30
BAND = 0.5  # 3値・7値の「ほぼ変わらない」の帯(σの倍数)
Q_FDR = 0.05
DEFAULT_SEED = 20261213
DEFAULT_PERMS = 5000
DEFAULT_DB = "F:/fx_trader/data/fx_trader.sqlite3"
HOLD_OUT = "2026-08-29"  # これ以降は読まない

FX_SYMBOLS = ["USD_JPY", "EUR_JPY", "GBP_JPY", "AUD_JPY", "NZD_JPY", "CAD_JPY"]
CRYPTO_SYMBOLS = ["BTC", "ETH", "XRP", "SOL", "BCH"]
ASSETS = {
    "fx": {
        "source": "gmo_fx",
        "price_types": ("bid", "ask"),
        "symbols": FX_SYMBOLS,
        "disc_start": "2023-10-28",
        "disc_end": "2025-01-01",
    },
    "crypto": {
        "source": "gmo_crypto",
        "price_types": ("trade",),
        "symbols": CRYPTO_SYMBOLS,
        "disc_start": "2021-04-15",
        "disc_end": "2025-01-01",
    },
}
CONF_START = "2025-01-01"
CONF_END = "2026-08-29"  # 排他的な終端(2026-08-28まで)


# {
#   "責務": {"to_ms": "日付文字列をUTC零時のミリ秒に直す"},
#   "処理": ["YYYY-MM-DDをUTCの日付として読み、エポックからのミリ秒にする"],
#   "引数": {"day": "YYYY-MM-DD形式の日付"},
#   "戻り値": {"ms": "UTC零時のミリ秒"}
# }
def to_ms(day: str) -> int:
    d = dt.datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=dt.UTC)
    return int(d.timestamp() * 1000)


# {
#   "責務": {"open_readonly": "価格のSQLiteを読み取り専用で開く"},
#   "処理": ["mode=roのURIで接続する(書き込みは起きない)"],
#   "引数": {"path": "SQLiteファイルのパス"},
#   "戻り値": {"db": "読み取り専用の接続"},
#   "エラー": {"sqlite3.OperationalError": "ファイルが開けない"}
# }
def open_readonly(path: str) -> sqlite3.Connection:
    uri = f"{Path(path).resolve().as_uri()}?mode=ro"
    return sqlite3.connect(uri, uri=True, timeout=30)


# {
#   "責務": {"_read_side": "1つの価格の種類の1分足を、時間範囲を絞って読む"},
#   "処理": ["主キーの順(取得元・銘柄・足・種類・開始)で範囲だけを読む", "文字列の価格を浮動小数に直す"],
#   "引数": {"db": "接続", "source": "取得元", "symbol": "銘柄", "price_type": "価格の種類",
#            "start_ms": "開始(含む)", "end_ms": "終了(含まない)"},
#   "戻り値": {"arr": "列(開始,始値,高値,安値,終値)のfloat64配列(行は時刻順)"}
# }
def _read_side(db, source, symbol, price_type, start_ms, end_ms) -> np.ndarray:
    parts = []
    step = 30 * 86400000  # 30日ずつ読み、一度に持つ行数を抑える
    for lo in range(start_ms, end_ms, step):
        hi = min(lo + step, end_ms)
        rows = db.execute(
            "SELECT start_ms, open, high, low, close FROM bars WHERE source=? AND symbol=?"
            " AND timeframe='1m' AND price_type=? AND start_ms>=? AND start_ms<? ORDER BY start_ms",
            (source, symbol, price_type, lo, hi),
        ).fetchall()
        if rows:
            parts.append(np.array(rows, dtype=object).astype(np.float64))
    if not parts:
        return np.empty((0, 5))
    return np.concatenate(parts).astype(np.float64)


# {
#   "責務": {"load_minutes": "銘柄の1分足(始値・高値・安値・終値)を読む。FXは買値と売値の中値"},
#   "処理": ["取得元と価格の種類を混ぜずに読む", "FXは同じ分に両方ある足だけを残し、買値と売値の平均を使う",
#            "終値は既存の規則(買値の終値と売値の終値の平均)に合わせる"],
#   "引数": {"db": "接続", "asset": "ASSETSのキー", "symbol": "銘柄", "start_ms": "開始", "end_ms": "終了(含まない)"},
#   "戻り値": {"ts,o,h,l,c": "時刻順の配列5本"}
# }
def load_minutes(db, asset: str, symbol: str, start_ms: int, end_ms: int):
    cfg = ASSETS[asset]
    sides = [_read_side(db, cfg["source"], symbol, p, start_ms, end_ms) for p in cfg["price_types"]]
    if len(sides) == 1:
        a = sides[0]
        return a[:, 0].astype(np.int64), a[:, 1], a[:, 2], a[:, 3], a[:, 4]
    bid, ask = sides
    _, ib, ia = np.intersect1d(bid[:, 0], ask[:, 0], return_indices=True)
    bid, ask = bid[ib], ask[ia]
    mid = (bid[:, 1:] + ask[:, 1:]) / 2
    return bid[:, 0].astype(np.int64), mid[:, 0], mid[:, 1], mid[:, 2], mid[:, 3]


# {
#   "責務": {"aggregate": "1分足を上の足に集約する"},
#   "処理": ["時刻にオフセットを足して足の長さで割り、同じ値の連続を1本にまとめる",
#            "始値は先頭、終値は末尾、高値は最大、安値は最小", "含まれる分の数が足の長さのmin_fill割未満の足は作らない(欠けは埋めない)"],
#   "引数": {"ts": "1分足の開始ms(昇順)", "o,h,l,c": "1分足の値", "step_min": "足の長さ(分)",
#            "offset_min": "区切りのずらし(分)", "min_fill": "足として認める最低の分の割合"},
#   "戻り値": {"agg": "dict(k=足の番号, t=足の開始ms, o,h,l,c, n=含まれる分の数)"},
#   "エラー": {"ValueError": "時刻が昇順でない"}
# }
def aggregate(ts, o, h, l, c, step_min: int, offset_min: int = 0, min_fill: float = 0.5) -> dict:  # noqa: E741
    ts = np.asarray(ts, dtype=np.int64)
    if len(ts) == 0:
        z = np.empty(0)
        return {
            "k": np.empty(0, np.int64),
            "t": np.empty(0, np.int64),
            "o": z,
            "h": z,
            "l": z,
            "c": z,
            "n": np.empty(0, np.int64),
            "step_ms": step_min * 60000,
        }
    if np.any(np.diff(ts) <= 0):
        raise ValueError("時刻が昇順ではありません")
    step = step_min * 60000
    off = offset_min * 60000
    key = (ts + off) // step
    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    ends = np.r_[starts[1:], len(ts)]
    n = ends - starts
    keep = n >= max(1, math.ceil(min_fill * step_min))
    st, en = starts[keep], ends[keep]
    k = key[st]
    return {
        "k": k,
        "t": k * step - off,
        "o": np.asarray(o)[st],
        "h": np.maximum.reduceat(np.asarray(h), starts)[keep],
        "l": np.minimum.reduceat(np.asarray(l), starts)[keep],
        "c": np.asarray(c)[en - 1],
        "n": n[keep],
        "step_ms": step,
    }


# {
#   "責務": {"log_returns": "隣り合う足の終値から対数の変化を作る"},
#   "処理": ["足の番号が連続しない所(休み・欠け)をまたぐ変化はNaNにする", "終値が0以下もNaNにする"],
#   "引数": {"k": "足の番号", "c": "終値"},
#   "戻り値": {"r": "対数の変化(先頭はNaN)"}
# }
def log_returns(k, c) -> np.ndarray:
    r = np.full(len(c), np.nan)
    if len(c) < 2:
        return r
    ok = (np.diff(k) == 1) & (c[1:] > 0) & (c[:-1] > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.log(c[1:] / c[:-1])
    r[1:] = np.where(ok, v, np.nan)
    return r


# {
#   "責務": {"standardize": "対数の変化を、その時点までのσで割ったzにする"},
#   "処理": ["その足を含む直近の窓の標準偏差(未来を使わない)を出し、0または不明はNaNにする", "zは変化をσで割る"],
#   "引数": {"r": "対数の変化"},
#   "戻り値": {"z": "標準化した変化"}
# }
def standardize(r) -> np.ndarray:
    sig = pd.Series(r).rolling(SIGMA_WINDOW, min_periods=SIGMA_MIN).std().to_numpy()
    sig = np.where(sig > 0, sig, np.nan)
    return r / sig


# {
#   "責務": {"fit_edges": "発見期間の値だけで、持ち方の区切りを決める"},
#   "処理": ["対数の変化は10分位の境界(重複は除く)", "7値は帯の外のzの絶対値を3等分する2つの境界",
#            "2値と3値は固定の境界で、データから決めない"],
#   "引数": {"rep": "持ち方", "r": "対数の変化", "z": "標準化した変化", "mask": "発見期間の足を示す真偽配列"},
#   "戻り値": {"edges": "区切りの配列(必要ない持ち方は空)"}
# }
def fit_edges(rep: str, r, z, mask) -> np.ndarray:
    if rep == "logret":
        v = r[mask & np.isfinite(r)]
        if len(v) == 0:
            return np.empty(0)
        return np.unique(np.quantile(v, np.linspace(0.1, 0.9, 9)))
    if rep == "bin7":
        a = np.abs(z[mask & np.isfinite(z)])
        a = a[a > BAND]
        if len(a) == 0:
            return np.array([BAND, BAND])
        return np.quantile(a, [1 / 3, 2 / 3])
    return np.empty(0)


# {
#   "責務": {"n_states": "持ち方ごとの状態数を返す"},
#   "引数": {"rep": "持ち方", "edges": "fit_edgesの結果"},
#   "戻り値": {"K": "状態数"}
# }
def n_states(rep: str, edges) -> int:
    return {"bin2": 2, "bin3": 3, "bin7": 7}.get(rep) or (len(edges) + 1)


# {
#   "責務": {"state_codes": "変化・zから状態の番号を作る(決めた区切りを当てるだけ)"},
#   "処理": ["その足の値だけで決める(後の足は見ない)", "決められない足(NaN、2値の同じ)は-1"],
#   "引数": {"rep": "持ち方", "r": "対数の変化", "z": "標準化した変化", "edges": "fit_edgesの区切り"},
#   "戻り値": {"code": "int8配列。0以上が状態、-1は無効"}
# }
def state_codes(rep: str, r, z, edges) -> np.ndarray:
    code = np.full(len(r), -1, dtype=np.int8)
    if rep == "logret":
        ok = np.isfinite(r)
        code[ok] = np.digitize(r[ok], edges)
    elif rep == "bin2":
        code[r > 0] = 1
        code[r < 0] = 0
    else:
        ok = np.isfinite(z)
        zz = np.where(ok, z, 0.0)
        if rep == "bin3":
            c = np.where(zz < -BAND, 0, np.where(zz > BAND, 2, 1))
        else:
            level = np.digitize(np.abs(zz), edges)  # 0=小,1=中,2=大(帯の外の絶対値)
            level = np.minimum(level, 2)
            c = np.where(zz > BAND, 4 + level, np.where(zz < -BAND, 2 - level, 3))
        code[ok] = c[ok]
    return code


# {
#   "責務": {"transitions": "今の状態と次の状態の組を、期間で切って取り出す"},
#   "処理": ["連続する2本(足の番号が1違い)で、両方の状態が有効な組だけを使う",
#            "今の足の開始が期間の始め以後、次の足の終わりが期間の終わり以前の組だけを残す(境界をまたぐ足は使わない)"],
#   "引数": {"code": "状態の番号", "k": "足の番号", "t": "足の開始ms", "start_ms": "期間の始め", "end_ms": "期間の終わり(含まない)", "step_ms": "足の長さ(ms)"},
#   "戻り値": {"a,b": "今の状態と次の状態の配列"}
# }
def transitions(code, k, t, start_ms: int, end_ms: int, step_ms: int):
    if len(code) < 2:
        return np.empty(0, np.int64), np.empty(0, np.int64)
    ok = (
        (code[:-1] >= 0)
        & (code[1:] >= 0)
        & (np.diff(k) == 1)
        & (t[:-1] >= start_ms)
        & (t[1:] + step_ms <= end_ms)
    )
    return code[:-1][ok].astype(np.int64), code[1:][ok].astype(np.int64)


# {
#   "責務": {"count_table": "状態の組から遷移表(件数)を作る"},
#   "引数": {"a": "今の状態", "b": "次の状態", "K": "状態数"},
#   "戻り値": {"T": "K×Kの件数表(行=今、列=次)"}
# }
def count_table(a, b, K: int) -> np.ndarray:
    return np.bincount(a * K + b, minlength=K * K).reshape(K, K)


# {
#   "責務": {"mi_bits": "遷移表の相互情報量(ビット)を出す"},
#   "処理": ["同時分布と周辺分布から sum p log2(p/(pa pb)) を求める"],
#   "引数": {"T": "件数表(2次元)"},
#   "戻り値": {"mi": "相互情報量(ビット)。件数0なら0"}
# }
def mi_bits(T) -> float:
    T = np.asarray(T, dtype=np.float64)
    n = T.sum()
    if n <= 0:
        return 0.0
    p = T / n
    pa = p.sum(axis=1, keepdims=True)
    pb = p.sum(axis=0, keepdims=True)
    nz = p > 0
    return float(np.sum(p[nz] * np.log2(p[nz] / (pa @ pb)[nz])))


# {
#   "責務": {"perm_test": "次の状態を並べ替えた帰無で、相互情報量のp値を出す"},
#   "処理": ["行和・列和を固定した表を乱数で抽出する(次の状態の並べ替えと同じ分布)", "p=(1+帰無が以上の数)/(1+回数)",
#            "乱数の種を固定すれば同じ値になる"],
#   "引数": {"T": "件数表", "perms": "回数", "seed": "乱数の種"},
#   "戻り値": {"mi,p": "観測の相互情報量(ビット)とp値。片側が1状態だけならp=1"}
# }
def perm_test(T, perms: int, seed: int):
    T = np.asarray(T)
    T = T[T.sum(axis=1) > 0][:, T.sum(axis=0) > 0]
    obs = mi_bits(T)
    if T.shape[0] < 2 or T.shape[1] < 2:
        return obs, 1.0
    rng = np.random.default_rng(seed)
    rt = random_table(T.sum(axis=1), T.sum(axis=0), seed=rng)
    ge = 0
    done = 0
    while done < perms:
        m = min(1000, perms - done)
        s = rt.rvs(m).astype(np.float64)
        n = s.sum(axis=(1, 2), keepdims=True)
        p = s / n
        pa = p.sum(axis=2, keepdims=True)
        pb = p.sum(axis=1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            term = np.where(p > 0, p * np.log2(p / (pa * pb)), 0.0)
        null = term.sum(axis=(1, 2))
        ge += int(np.sum(null >= obs - 1e-12))
        done += m
    return obs, (1 + ge) / (1 + perms)


# {
#   "責務": {"_mi_from_counts": "K*Kの件数表(複数)から相互情報量(ビット)を一括で出す"},
#   "引数": {"s": "形(m,K,K)の件数表"},
#   "戻り値": {"mi": "形(m,)の相互情報量"}
# }
def _mi_batch(s) -> np.ndarray:
    s = s.astype(np.float64)
    p = s / s.sum(axis=(1, 2), keepdims=True)
    pa = p.sum(axis=2, keepdims=True)
    pb = p.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(p > 0, p * np.log2(p / (pa * pb)), 0.0)
    return term.sum(axis=(1, 2))


# {
#   "責務": {"dep_null_test": "依存を保つ帰無(循環シフトまたはブロック並べ替え)で相互情報量のp値を出す"},
#   "処理": ["次の状態の系列bを、今の状態aに対してずらす/ブロック単位で並べ替える。bの時間の依存(自己相関・ボラの集まり)はほぼ保たれ、aとの対応だけが壊れる",
#            "shift: 乱数のずらし量をsqrt(n)以上、n-sqrt(n)以下から選ぶ(先行遅行の遅れは1足なので、それより十分大きい)。"
#            "ずらし量が小さいほど対応が残り帰無が保守的になるため、下限をsqrt(n)にした",
#            "block: 長さ block_len(既定sqrt(n))のブロックの順を並べ替える。ブロック内の依存を保つ。末尾の短いブロックも1つとして並べる",
#            "p=(1+帰無が以上の数)/(1+回数)。帰無が以上の数が stop_ge に達したらそこで打ち切る"
#            "(その時点でp>=Q_FDRが確定し、BHでも有意になり得ない。乱数の消費は種で決まるため再現する)"],
#   "引数": {"a": "今の状態", "b": "次の状態", "K": "状態数", "perms": "回数", "seed": "乱数の種",
#            "method": "'shift'か'block'", "block_len": "blockの長さ(Noneならceil(sqrt(n)))",
#            "with_mean": "Trueなら帰無の相互情報量の平均も返す"},
#   "戻り値": {"mi,p": "観測の相互情報量(ビット)とp値。件数が少ない・片側1状態ならp=1。with_mean時は(mi,p,帰無の平均,実行した回数)で、平均は実行した回数の分。shiftで取れるずらし量が回数以下なら全部を1回ずつ数え、p値の最小は1/(通り数+1)"}
# }
def dep_null_test(
    a, b, K: int, perms: int, seed: int, method: str = "shift", block_len=None, with_mean=False
):
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    n = len(a)
    obs = mi_bits(count_table(a, b, K)) if n else 0.0
    out = (lambda p, nm, nd=0: (obs, p, nm, nd)) if with_mean else (lambda p, nm, nd=0: (obs, p))
    if n < 4 or len(np.unique(a)) < 2 or len(np.unique(b)) < 2:
        return out(1.0, None)
    rng = np.random.default_rng(seed)
    nsum = 0.0
    ak = (a * K).astype(np.int32)
    ge = 0
    done = 0
    if method == "shift":
        lo = max(2, math.ceil(math.sqrt(n)))
        hi = n - lo
        if hi < lo:
            return out(1.0, None)
        b2 = np.concatenate([b, b]).astype(np.int32)
        if hi - lo + 1 <= perms:
            # 取れるずらし量が回数以下なら、全部を1回ずつ数える(重複抽出でp値の分解能を偽らない)
            shifts = np.arange(lo, hi + 1)
        else:
            shifts = rng.integers(lo, hi + 1, size=perms)
        perms = len(shifts)
    else:
        L = block_len or max(2, math.ceil(math.sqrt(n)))
        starts = np.arange(0, n, L)
        nb = len(starts)
        if nb < 3:
            return out(1.0, None)
    stop_ge = math.ceil(Q_FDR * (1 + perms))
    chunk = 100
    while done < perms and ge < stop_ge:
        m = min(chunk, perms - done)
        tabs = np.empty((m, K, K), dtype=np.int64)
        for i in range(m):
            if method == "shift":
                sh = int(shifts[done + i])
                bb = b2[sh : sh + n]
            else:
                order = rng.permutation(nb)
                bb = np.concatenate([b[starts[j] : starts[j] + L] for j in order])
                if len(bb) != n:  # 末尾が短いブロックを動かした場合は長さが合わない
                    bb = bb[:n] if len(bb) > n else np.concatenate([bb, b[: n - len(bb)]])
            tabs[i] = np.bincount(ak + bb, minlength=K * K).reshape(K, K)
        null = _mi_batch(tabs)
        ge += int(np.sum(null >= obs - 1e-12))
        nsum += float(null.sum())
        done += m
    return out((1 + ge) / (1 + done), nsum / done if done else None, done)


# {
#   "責務": {"top_cell": "期待との差(標準化残差)が最大の遷移セルを返す"},
#   "処理": ["件数がMIN_CELL以上のセルだけを対象にする", "期待は 行和×列和/総数"],
#   "引数": {"T": "K×Kの件数表"},
#   "戻り値": {"cell": "(今, 次, 残差)。対象がなければNone"}
# }
def top_cell(T):
    T = np.asarray(T, dtype=np.float64)
    n = T.sum()
    if n <= 0:
        return None
    exp = np.outer(T.sum(axis=1), T.sum(axis=0)) / n
    with np.errstate(divide="ignore", invalid="ignore"):
        res = np.where(exp > 0, (T - exp) / np.sqrt(exp), 0.0)
    res = np.where(T >= MIN_CELL, res, 0.0)
    i, j = np.unravel_index(np.argmax(np.abs(res)), res.shape)
    if res[i, j] == 0:
        return None
    return int(i), int(j), float(res[i, j])


# {
#   "責務": {"bh_adjust": "Benjamini-Hochbergの補正後の値(q値)を出す"},
#   "引数": {"p": "p値の配列"},
#   "戻り値": {"q": "補正後の値(同じ並び)"}
# }
def bh_adjust(p) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    m = len(p)
    if m == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * m / (np.arange(m) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(q, 1.0)
    return out


# {
#   "責務": {"_table_stats": "1期間の遷移表から、件数・参考セル数・相互情報量・p値を出す"},
#   "引数": {"T": "件数表", "perms": "回数", "seed": "乱数の種", "null": "'perm'(次の状態の並べ替え)・'shift'・'block'",
#            "ab": "今と次の状態の組(a,b)。shift・blockで使う"},
#   "戻り値": {"stats": "dict(n, ref_cells, share_ok, mi_bits, p)"}
# }
def _table_stats(T, perms: int, seed: int, null: str = "perm", ab=None) -> dict:
    n = int(T.sum())
    big = T[T >= MIN_CELL].sum()
    if null == "perm":
        mi, p = perm_test(T, perms, seed)
        nm, nd = None, perms
    else:
        mi, p, nm, nd = dep_null_test(ab[0], ab[1], T.shape[0], perms, seed, null, with_mean=True)
    return {
        "mi_null_mean": nm,
        "n_null": nd,
        "n": n,
        "ref_cells": int(np.sum((T > 0) & (T < MIN_CELL))),
        "ref_cell_list": [
            [int(i), int(j), int(T[i, j])] for i, j in zip(*np.nonzero((T > 0) & (T < MIN_CELL)))
        ],
        "share_ok": float(big / n) if n else 0.0,
        "mi_bits": mi,
        "p": p,
    }


# {
#   "責務": {"cell_kind": "最大の遷移セルが、向きの関係か大きさの関係かを注記する(判定には使わない)"},
#   "処理": ["状態を符号(下=-1、ほぼ変わらない=0、上=+1)に直す", "今も次も0でない符号なら「向き」、それ以外は「大きさ」"],
#   "引数": {"rep": "持ち方", "i": "今の状態", "j": "次の状態", "edges": "区切り"},
#   "戻り値": {"kind": "'direction'か'magnitude'"}
# }
def cell_kind(rep: str, i: int, j: int, edges) -> str:
    def sign(x: int) -> int:
        if rep == "bin2":
            return 1 if x == 1 else -1
        if rep == "bin3":
            return x - 1
        if rep == "bin7":
            return int(np.sign(x - 3))
        neg = int(np.sum(np.asarray(edges) < 0))  # 対数の変化: 負の側の状態数
        return -1 if x < neg else 1

    return "direction" if sign(i) != 0 and sign(j) != 0 else "magnitude"


# {
#   "責務": {"next_bar_index": "損益用の「今の足」の位置を返す(次の足の状態が有効かは見ない)"},
#   "処理": ["今の状態が有効で、次の足が連続し次の足の変化があり、今の足の開始が期間の始め以後・次の足の終わりが期間の終わり以前の位置",
#            "次の足の状態(将来の値)では絞らない(変化が0などの取引も損益と費用に数える)"],
#   "引数": {"code": "状態", "r": "対数の変化", "k": "足の番号", "t": "足の開始ms", "start_ms": "期間の始め",
#            "end_ms": "期間の終わり(含まない)", "step_ms": "足の長さ"},
#   "戻り値": {"idx": "今の足の位置(int64配列)"}
# }
def next_bar_index(code, r, k, t, start_ms: int, end_ms: int, step_ms: int) -> np.ndarray:
    if len(code) < 2:
        return np.empty(0, np.int64)
    ok = (
        (code[:-1] >= 0)
        & (np.diff(k) == 1)
        & (t[:-1] >= start_ms)
        & (t[1:] + step_ms <= end_ms)
        & np.isfinite(r[1:])
    )
    return np.flatnonzero(ok).astype(np.int64)


# {
#   "責務": {"rule_pnl": "状態→向きの規則の、費用の後の損益(bp・円)を出す。発見で規則を決め、確認で測る"},
#   "処理": ["規則: 発見期間で、今の状態ごとに次の足の対数の変化の平均を出し、その符号の向きに建てる(平均0の状態は建てない)",
#            "確認期間の、今の状態が有効で次の足がある各足で、損益(bp)=向き×次の足の変化(bp) − 往復費用COST_BP(次の足の状態では絞らない)。1足を1取引とする",
#            "1取引の円=元手RULE_CAPITAL_YEN×損益(bp)/1万(倍率1倍・複利なし)。1年の円=取引数/確認期間の年数×1取引の円",
#            "状態ごとの次の足の平均(bp)は発見期間の値で、各状態の件数を添える"],
#   "引数": {"code": "状態", "r": "対数の変化", "k": "足の番号", "t": "足の開始ms", "K": "状態数",
#            "disc": "(始め,終わり)ms", "conf": "(始め,終わり)ms", "step_ms": "足の長さ"},
#   "戻り値": {"res": "dict(cond_mean_bp, cond_n, direction, n_trades, gross_bp, net_bp, yen_per_trade, yen_per_year)"}
# }
def rule_pnl(code, r, k, t, K: int, disc, conf, step_ms: int) -> dict:
    nxt = np.r_[r[1:], np.nan]  # 今の足の次の足の変化
    out = {}
    cur = {}
    for name, (lo, hi) in (("disc", disc), ("conf", conf)):
        idx = next_bar_index(code, r, k, t, lo, hi, step_ms)
        cur[name] = (code[idx].astype(np.int64), nxt[idx] * 1e4)
    a, x = cur["disc"]
    cm = np.zeros(K)
    cn = np.bincount(a, minlength=K)
    if len(a):
        cm = np.bincount(a, weights=x, minlength=K) / np.maximum(cn, 1)
    direction = np.sign(cm)
    a2, x2 = cur["conf"]
    cn2 = np.bincount(a2, minlength=K)
    cm2 = np.bincount(a2, weights=x2, minlength=K) / np.maximum(cn2, 1) if len(a2) else np.zeros(K)
    d = direction[a2]
    traded = d != 0
    pnl = d[traded] * x2[traded] - COST_BP
    yrs = (conf[1] - conf[0]) / (365.25 * 86400000)
    nt = int(traded.sum())
    net = float(pnl.mean()) if nt else 0.0
    gross = float((d[traded] * x2[traded]).mean()) if nt else 0.0
    ypt = RULE_CAPITAL_YEN * net / 1e4
    return {
        "cond_mean_bp": [float(v) for v in cm],
        "cond_n": [int(v) for v in cn],
        "cond_mean_bp_conf": [float(v) for v in cm2],
        "cond_n_conf": [int(v) for v in cn2],
        "direction": [int(v) for v in direction],
        "n_trades": nt,
        "gross_bp": gross,
        "net_bp": net,
        "yen_per_trade": float(ypt),
        "yen_per_year": float(ypt * nt / yrs) if yrs > 0 else 0.0,
    }


# {
#   "責務": {"scan_series": "1銘柄・1足・1持ち方の単位について、発見と確認の遷移表と検定を作る"},
#   "処理": ["発見期間だけで区切りを決める", "決めた区切りを発見と確認に当て、それぞれの遷移表を作る",
#            "発見はMIの順列検定と最大残差のセル、確認は同じ区切りでMIと同じセルの向きを調べる",
#            "遷移の割合のJUDGE_SHARE以上が30件以上のセルに入らない単位は参考(判定に使わない)"],
#   "引数": {"agg": "aggregateの結果", "rep": "持ち方", "bounds": "(発見の始め, 発見の終わり, 確認の始め, 確認の終わり)のms",
#            "perms": "回数", "seed": "乱数の種(単位ごとに変える)", "null": "帰無の方法(perm・shift・block)"},
#   "戻り値": {"unit": "単位の結果dict(BH補正前)"}
# }
def scan_series(agg: dict, rep: str, bounds, perms: int, seed: int, null: str = "perm") -> dict:
    d0, d1, c0, c1 = bounds
    k, t = agg["k"], agg["t"]
    r = log_returns(k, agg["c"])
    z = standardize(r)
    edges = fit_edges(rep, r, z, t + agg["step_ms"] <= d1)  # 足の終わりが発見の終わり以前の足だけ
    K = n_states(rep, edges)
    code = state_codes(rep, r, z, edges)
    unit = {"rep": rep, "K": K, "edges": [float(x) for x in edges]}
    for name, (lo, hi), sd in (("disc", (d0, d1), seed), ("conf", (c0, c1), seed + 1)):
        a, b = transitions(code, k, t, lo, hi, agg["step_ms"])
        T = count_table(a, b, K)
        st = _table_stats(T, perms, sd, null, (a, b))
        st["table"] = T.tolist()
        st["momentum_corr"] = (
            float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and a.std() > 0 and b.std() > 0 else None
        )
        unit[name] = st
    Td = np.array(unit["disc"]["table"])
    Tc = np.array(unit["conf"]["table"])
    tc = top_cell(Td)
    unit["top_cell"] = (
        None
        if tc is None
        else {
            "from": tc[0],
            "to": tc[1],
            "resid": tc[2],
            "kind": cell_kind(rep, tc[0], tc[1], edges),
        }
    )
    unit["rule"] = rule_pnl(code, r, k, t, K, (d0, d1), (c0, c1), agg["step_ms"])
    unit["judged"] = unit["disc"]["share_ok"] >= JUDGE_SHARE and K >= 2
    if tc is not None:
        i, j, res = tc
        n = Tc.sum()
        exp = Tc[i].sum() * Tc[:, j].sum() / n if n else 0.0
        cres = (Tc[i, j] - exp) / math.sqrt(exp) if exp > 0 else 0.0
        unit["conf_cell"] = {
            "count": int(Tc[i, j]),
            "resid": float(cres),
            "same_direction": bool(Tc[i, j] >= MIN_CELL and cres * res > 0),
        }
    else:
        unit["conf_cell"] = {"count": 0, "resid": 0.0, "same_direction": False}
    return unit


# {
#   "責務": {"finalize": "全単位を1つの族としてBH補正し、判定をつける"},
#   "処理": ["参考の単位はp=1として族に入れる(試した数は全単位)", "発見でq<=5%を有意とする",
#            "有意な単位だけの確認のp値を、さらにBH補正し、q<=5%かつ同じ向きなら合格"],
#   "引数": {"units": "scan_seriesの結果のリスト(各々にkeyを持つ)"},
#   "戻り値": {"summary": "dict(trials, judged, discovery_sig, passed)"}
# }
def finalize(units: list[dict]) -> dict:
    p = np.array([u["disc"]["p"] if u["judged"] else 1.0 for u in units])
    q = bh_adjust(p)
    for u, qq in zip(units, q):
        u["q_disc"] = float(qq)
        u["sig_disc"] = bool(u["judged"] and qq <= Q_FDR)
        u["q_conf"] = None
    sig = [u for u in units if u["sig_disc"]]
    if sig:
        qc = bh_adjust(np.array([u["conf"]["p"] for u in sig]))
        for u, x in zip(sig, qc):
            u["q_conf"] = float(x)
    passed = 0
    for u in units:
        if not u["judged"]:
            u["verdict"] = "reference"
        elif not u["sig_disc"]:
            u["verdict"] = "fail"
        elif u["q_conf"] is not None and u["q_conf"] <= Q_FDR and u["conf_cell"]["same_direction"]:
            u["verdict"] = "pass"
            passed += 1
        else:
            u["verdict"] = "discovery_only"
    return {
        "trials": len(units),
        "judged": sum(u["judged"] for u in units),
        "discovery_significant": len(sig),
        "passed": passed,
    }


# {
#   "責務": {"unit_seed": "単位の名前から決まる乱数の種を返す(実行順に依存しない)"},
#   "引数": {"base": "基準の種", "key": "単位の名前"},
#   "戻り値": {"seed": "整数の種"}
# }
def unit_seed(base: int, key: str) -> int:
    return base + zlib.crc32(key.encode()) * 2


# {
#   "責務": {"run_scan": "指定の銘柄・足・持ち方をすべて走査して結果を返す"},
#   "処理": ["銘柄ごとに1分足を読み(保留期間は読まない)", "足ごとに集約し、持ち方ごとにscan_seriesを呼ぶ",
#            "全単位をfinalizeでBH補正する", "periodsには実際に使った発見の始めを記録する"],
#   "引数": {"args": "解析済みの引数"},
#   "戻り値": {"result": "出力JSONにするdict"}
# }
def run_scan(args) -> dict:
    db = open_readonly(args.db)
    units = []
    periods = {}
    hold = to_ms(HOLD_OUT)
    for asset in args.assets:
        cfg = ASSETS[asset]
        syms = [s for s in (args.symbols or cfg["symbols"]) if s in cfg["symbols"]]
        disc_start = args.disc_start.get(asset) or cfg["disc_start"]
        d0 = to_ms(disc_start)
        d1 = to_ms(cfg["disc_end"])
        c0 = to_ms(CONF_START)
        c1 = min(to_ms(args.conf_end), hold)
        periods[asset] = {
            "discovery": [disc_start, cfg["disc_end"]],
            "confirm": [CONF_START, args.conf_end],
            "source": cfg["source"],
            "price_types": list(cfg["price_types"]),
        }
        for sym in syms:
            t0 = time.time()
            ts, o, h, l, c = load_minutes(db, asset, sym, d0, c1)  # noqa: E741
            print(
                f"[load] {asset}/{sym} {len(ts)} rows {time.time() - t0:.1f}s",
                file=sys.stderr,
                flush=True,
            )
            if len(ts) == 0:
                continue
            for fname in args.frames:
                fm = FRAMES[fname]
                agg = aggregate(ts, o, h, l, c, fm, DAY_OFFSET_MIN if fname == "1d" else 0)
                for rep in args.reps:
                    key = f"{asset}/{sym}/{fname}/{rep}"
                    u = scan_series(
                        agg,
                        rep,
                        (d0, d1, c0, c1),
                        args.perms,
                        unit_seed(args.seed, key),
                        args.null,
                    )
                    u.update({"key": key, "asset": asset, "symbol": sym, "frame": fname})
                    units.append(u)
            print(f"[done] {asset}/{sym} {time.time() - t0:.1f}s", file=sys.stderr, flush=True)
    summary = finalize(units)
    return {
        "design": "docs/features/multi-timeframe-relations.md 段階1",
        "periods": periods,
        "holdout_not_read_from": HOLD_OUT,
        "seed": args.seed,
        "perms": args.perms,
        "null": NULL_LABELS[args.null],
        "tried_cells": summary["trials"],
        "summary": summary,
        "min_cell": MIN_CELL,
        "judge_share": JUDGE_SHARE,
        "fdr": Q_FDR,
        "sigma_window": SIGMA_WINDOW,
        "band": BAND,
        "frames": args.frames,
        "reps": args.reps,
        "cost_yen": f"状態→向きの規則(発見で向きを決め確認で測る)。往復費用{COST_BP}bp、元手{RULE_CAPITAL_YEN}円、倍率1。判定には使わない",
        "units": units,
    }


NULL_LABELS = {
    "perm": "次の状態の並べ替え(行和・列和固定の表の抽出。乱数の種を固定)",
    "shift": "次の状態の系列の循環シフト(ずらし量は乱数でsqrt(n)以上。依存を保つ。乱数の種を固定)",
    "block": "次の状態の系列のブロック並べ替え(長さsqrt(n)。依存を保つ。乱数の種を固定)",
}
COLORS = {"pass": "#2e9d4f", "discovery_only": "#e8a33d", "fail": "#c9ccd1", "reference": "#ffffff"}
LABELS = {
    "pass": "合格",
    "discovery_only": "発見のみ(確認で不成立)",
    "fail": "有意でない",
    "reference": "参考(判定に使わない)",
}


# {
#   "責務": {"build_html": "足×持ち方のヒートマップを、自己完結のSVG入りHTMLにする"},
#   "処理": ["銘柄ごとに4行(持ち方)×足の列のSVGを手で書く", "色は判定、数字は発見期間の相互情報量(ビット)", "外部の読み込みは使わない"],
#   "引数": {"res": "run_scanの結果"},
#   "戻り値": {"text": "HTML文字列"}
# }
def build_html(res: dict) -> str:
    frames, reps = res["frames"], res["reps"]
    by = {}
    for u in res["units"]:
        by.setdefault((u["asset"], u["symbol"]), {})[(u["frame"], u["rep"])] = u
    cw, ch, lx, ty = 92, 34, 70, 24
    out = [
        "<!doctype html><html lang='ja'><meta charset='utf-8'><title>多時間足の関係探索 段階1</title>",
        "<style>body{font:14px sans-serif;margin:20px}h2{margin:18px 0 4px}svg{border:1px solid #ddd}"
        "table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:2px 8px}</style>",
        "<h1>多時間足・多表現の関係探索(段階1)</h1>",
    ]
    s = res["summary"]
    out.append(
        f"<p>試したセル数 {s['trials']}(判定に使えたもの {s['judged']})。BH補正(偽発見率 {int(res['fdr'] * 100)}%)。"
        f"発見で有意 {s['discovery_significant']}、合格 {s['passed']}。乱数の種 {res['seed']}。"
        f"費用の後の円はこのHTMLに表示していません(結果JSONのunits内のruleにあります。判定には使いません)。</p>"
    )
    out.append(
        "<p>"
        + " ".join(
            f"<span style='background:{COLORS[v]};border:1px solid #888;padding:1px 8px'>{LABELS[v]}</span>"
            for v in COLORS
        )
        + " 数字=発見期間の相互情報量(ビット)</p>"
    )
    for (asset, sym), cells in by.items():
        w, h = lx + cw * len(frames), ty + ch * len(reps)
        out.append(f"<h2>{html.escape(asset)} / {html.escape(sym)}</h2>")
        out.append(
            f"<svg width='{w}' height='{h}' xmlns='http://www.w3.org/2000/svg' font-size='11'>"
        )
        for ci, f in enumerate(frames):
            out.append(
                f"<text x='{lx + ci * cw + cw / 2}' y='16' text-anchor='middle'>{html.escape(f)}</text>"
            )
        for ri, rp in enumerate(reps):
            out.append(f"<text x='4' y='{ty + ri * ch + ch / 2 + 4}'>{html.escape(rp)}</text>")
            for ci, f in enumerate(frames):
                u = cells.get((f, rp))
                if u is None:
                    continue
                x, y = lx + ci * cw, ty + ri * ch
                tip = html.escape(
                    f"{u['key']} n={u['disc']['n']} q={u['q_disc']:.3g} {LABELS[u['verdict']]}"
                )
                out.append(
                    f"<g><title>{tip}</title><rect x='{x}' y='{y}' width='{cw}' height='{ch}' "
                    f"fill='{COLORS[u['verdict']]}' stroke='#888'/>"
                    f"<text x='{x + cw / 2}' y='{y + ch / 2 + 4}' text-anchor='middle'>{u['disc']['mi_bits']:.4f}</text></g>"
                )
        out.append("</svg>")
    out.append("<h2>合格したセル</h2>")
    passed = [u for u in res["units"] if u["verdict"] == "pass"]
    if not passed:
        out.append("<p>合格は0件です。</p>")
    else:
        out.append(
            "<table><tr><th>単位</th><th>q(発見)</th><th>q(確認)</th><th>最大のセル(今→次)</th><th>確認の残差</th></tr>"
        )
        for u in passed:
            tc = u["top_cell"]
            out.append(
                f"<tr><td>{html.escape(u['key'])}</td><td>{u['q_disc']:.3g}</td><td>{u['q_conf']:.3g}</td>"
                f"<td>{tc['from']}→{tc['to']}</td><td>{u['conf_cell']['resid']:.2f}</td></tr>"
            )
        out.append("</table>")
    out.append("</html>")
    return "\n".join(out)


# {
#   "責務": {"all_shifts_done": "循環シフト帰無で、取れるずらし量を全部数えたかを返す(早期打ち切りは含めない)"},
#   "処理": ["ずらし量はceil(sqrt(n))(最低2)以上n-その値以下。通り数が回数以下で、実行回数が通り数と同じなら全列挙"],
#   "引数": {"n": "遷移数", "n_null": "実行した回数", "perms": "指定の回数"},
#   "戻り値": {"full": "全列挙ならTrue"}
# }
def all_shifts_done(n: int, n_null: int, perms: int) -> bool:
    ways = n - 2 * max(2, math.ceil(math.sqrt(n))) + 1
    return bool(0 < ways <= perms and n_null == ways)


# {
#   "責務": {"write_new": "出力ファイルを排他的に作って書く(既存なら書かない)"},
#   "引数": {"path": "出力先", "text": "内容"},
#   "戻り値": {"ok": "書けたらTrue、既にあればFalse"},
#   "副作用": ["親ディレクトリを作り、ファイルを作る"]
# }
def write_new(path, text: str) -> bool:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        with p.open("x", encoding="utf-8") as f:
            f.write(text)
    except FileExistsError:
        return False
    return True


# {
#   "責務": {"build_comparison": "新しい帰無の結果の件数・既存との差・足と持ち方ごとの合格件数・費用後の円を集計する"},
#   "処理": ["判定ごとの件数", "既存JSON(--compare)があれば同じkeyで合格の残り・消えた・増えたを出す",
#            "足ごと・持ち方ごとの合格件数", "合格のうち費用後の1年の円が正の件数(判定は変えない)",
#            "全列挙の件数は循環シフトで全ずらし量を数えた判定対象だけ", "単位が0件でも0件の集計を返す"],
#   "引数": {"res": "run_scanの結果", "old": "既存のJSONを読んだdict。なければNone"},
#   "戻り値": {"comp": "集計のdict"}
# }
def build_comparison(res: dict, old) -> dict:
    units = res["units"]
    cnt = {
        v: sum(u["verdict"] == v for u in units)
        for v in ("pass", "discovery_only", "fail", "reference")
    }
    passed = [u for u in units if u["verdict"] == "pass"]
    by_frame, by_rep, by_kind = {}, {}, {}
    for u in passed:
        kd = u["top_cell"]["kind"] if u["top_cell"] else None
        by_kind[kd] = by_kind.get(kd, 0) + 1
        kr = f"{u['rep']}/{kd}"
        by_kind[kr] = by_kind.get(kr, 0) + 1
        by_frame[u["frame"]] = by_frame.get(u["frame"], 0) + 1
        by_rep[u["rep"]] = by_rep.get(u["rep"], 0) + 1
    comp = {
        "counts": cnt,
        "pass_by_frame": by_frame,
        "pass_by_rep": by_rep,
        "pass_by_kind": by_kind,
        "n_null_min": min((u["disc"]["n_null"] for u in units), default=0),
        "cells_fully_enumerated": sum(
            res["null"] == NULL_LABELS["shift"]
            and u["judged"]
            and all_shifts_done(u["disc"]["n"], u["disc"]["n_null"], res["perms"])
            for u in units
        ),
        "pass_positive_yen_per_year": sum(u["rule"]["yen_per_year"] > 0 for u in passed),
        "all_positive_yen_per_year": sum(u["rule"]["yen_per_year"] > 0 for u in units),
        "pass_list": [
            {
                "key": u["key"],
                "q_disc": u["q_disc"],
                "q_conf": u["q_conf"],
                "mi_bits": u["disc"]["mi_bits"],
                "mi_null_mean": u["disc"]["mi_null_mean"],
                "net_bp": u["rule"]["net_bp"],
                "yen_per_year": u["rule"]["yen_per_year"],
            }
            for u in sorted(passed, key=lambda x: x["q_disc"])
        ],
    }
    if old:
        ov = {u["key"]: u["verdict"] for u in old["units"]}
        nv = {u["key"]: u["verdict"] for u in units}
        op = {k for k, v in ov.items() if v == "pass"}
        np_ = {k for k, v in nv.items() if v == "pass"}
        comp["old_counts"] = {
            v: sum(x == v for x in ov.values())
            for v in ("pass", "discovery_only", "fail", "reference")
        }
        comp["common_cells"] = len(set(ov) & set(nv))
        comp["kept_pass"] = sorted(op & np_)
        comp["lost_pass"] = sorted(op - np_)
        comp["new_pass"] = sorted(np_ - op)
        kind = {u["key"]: (u["top_cell"] or {}).get("kind") for u in units}
        for nm_, ks in (("kept", comp["kept_pass"]), ("lost", comp["lost_pass"])):
            c = {}
            for k_ in ks:
                kk = f"{k_.split('/')[3]}/{kind.get(k_)}"
                c[kk] = c.get(kk, 0) + 1
            comp[f"{nm_}_pass_by_rep_kind"] = c
        comp["lost_pass_now_verdict"] = {k: nv.get(k) for k in comp["lost_pass"]}
    return comp


# {
#   "責務": {"parse_args": "コマンドの引数を読む"},
#   "引数": {"argv": "引数のリスト(省略時はコマンドライン)"},
#   "戻り値": {"args": "解析結果"}
# }
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--assets", nargs="+", default=["fx", "crypto"], choices=list(ASSETS))
    ap.add_argument("--symbols", nargs="*", default=None, help="銘柄(既定は各資産の一覧)")
    ap.add_argument("--frames", nargs="+", default=list(FRAMES), choices=list(FRAMES))
    ap.add_argument("--reps", nargs="+", default=list(REPS), choices=list(REPS))
    ap.add_argument("--fx-disc-start", default=None, help="FXの発見の始め(既定 2023-10-28)")
    ap.add_argument(
        "--crypto-disc-start", default=None, help="暗号資産の発見の始め(既定 2021-04-15)"
    )
    ap.add_argument(
        "--conf-end", default=CONF_END, help="確認の終わり(含まない。保留以降は読まない)"
    )
    ap.add_argument("--perms", type=int, default=DEFAULT_PERMS)
    ap.add_argument("--null", default="perm", choices=list(NULL_LABELS), help="帰無の方法")
    ap.add_argument("--compare", default=None, help="比較する既存のJSON(同じセルの判定の差を出す)")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--db", default=DEFAULT_DB)
    ap.add_argument("--out-json", default="results/discovery/multi_tf_scan.json")
    ap.add_argument("--out-html", default="results/discovery/multi_tf_scan.html")
    a = ap.parse_args(argv)
    a.disc_start = {"fx": a.fx_disc_start, "crypto": a.crypto_disc_start}
    if to_ms(a.conf_end) > to_ms(HOLD_OUT):
        ap.error(f"確認の終わりは{HOLD_OUT}以前にしてください(保留は読みません)")
    return a


# {
#   "責務": {"main": "走査を実行してJSONとHTMLを書き出す"},
#   "処理": ["run_scanの結果をJSONに、build_htmlの結果をHTMLに書く"],
#   "引数": {"argv": "引数のリスト"},
#   "戻り値": {"code": "終了コード(0=成功)"},
#   "副作用": ["results/discovery配下の2ファイルを書く"]
# }
def main(argv=None) -> int:
    args = parse_args(argv)
    res = run_scan(args)
    old = json.loads(Path(args.compare).read_text(encoding="utf-8")) if args.compare else None
    res["comparison"] = build_comparison(res, old)
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    Path(args.out_html).write_text(build_html(res), encoding="utf-8")
    print(json.dumps(res["summary"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
