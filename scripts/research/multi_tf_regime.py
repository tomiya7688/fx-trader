"""多時間足スキャンの局面による分割(段階2)。

事前登録: docs/verification/20261214-multi-tf-regime-preregistration.md
段階1(循環シフト帰無)で発見の補正後に有意だった177セルを、局面
(荒れ・大きな動き・時間帯・曜日・区間の位置)で分け、セル×局面×局面の値を1単位として、
全単位を1つのBH族で補正する。局面は判断の時刻(今の足の終わり)までの値だけで決め、
荒れの閾値は発見期間の値だけで決める。保留(2026-08-29以降)は読まない。
"""

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import multi_tf_scan as m  # noqa: E402

FAMILIES = ("vol", "jump", "session", "weekday", "range")
FAMILY_SIZES = {
    "fx": {"vol": 2, "jump": 2, "session": 4, "weekday": 5, "range": 3},
    "crypto": {"vol": 2, "jump": 2, "session": 4, "weekday": 7, "range": 3},
}
VALUE_NAMES = {
    "vol": ["低", "高"],
    "jump": ["通常", "大きな動き"],
    "session": ["東京(0-7)", "ロンドン(7-13)", "ニューヨーク(13-21)", "その他(21-24)"],
    "weekday": ["月", "火", "水", "木", "金", "土", "日"],
    "range": ["下位", "中位", "上位"],
}
VOL_WINDOW = 20
JUMP_MULT = 2.0
RANGE_WINDOW = 60
MIN_N = m.MIN_CELL  # 単位の遷移がこれ未満なら「参考」(両期間とも)
DEFAULT_SOURCE = "results/discovery/multi_tf_scan_null_shift.json"
DEFAULT_OUT = "results/discovery/multi_tf_regime.json"


# {
#   "責務": {"is_judged": "単位を判定に使えるかを返す(両期間とも件数がMIN_N以上で、状態が2つ以上)"},
#   "引数": {"n_disc": "発見の遷移数", "n_conf": "確認の遷移数", "K": "状態数"},
#   "戻り値": {"ok": "判定に使えるならTrue"}
# }
def is_judged(n_disc: int, n_conf: int, K: int) -> bool:
    return n_disc >= MIN_N and n_conf >= MIN_N and K >= 2


# {
#   "責務": {"session_bucket": "判断の時刻(UTC)から時間帯の番号を返す"},
#   "処理": ["0〜7時=0(東京)、7〜13時=1(ロンドン)、13〜21時=2(ニューヨーク)、21〜24時=3(その他)"],
#   "引数": {"ms": "判断の時刻(ミリ秒)の配列"},
#   "戻り値": {"b": "int8配列"}
# }
def session_bucket(ms) -> np.ndarray:
    hour = (np.asarray(ms, dtype=np.int64) // 3600000) % 24
    return np.digitize(hour, [7, 13, 21]).astype(np.int8)


# {
#   "責務": {"weekday_bucket": "判断の時刻(UTC)から曜日の番号(月=0)を返す"},
#   "処理": ["FXは土日を-1(無効)にする(事前登録は月〜金の5区分)。暗号資産は7区分"],
#   "引数": {"ms": "判断の時刻(ミリ秒)の配列", "asset": "'fx'か'crypto'"},
#   "戻り値": {"b": "int8配列(無効は-1)"}
# }
def weekday_bucket(ms, asset: str) -> np.ndarray:
    wd = ((np.asarray(ms, dtype=np.int64) // 86400000) + 3) % 7  # 1970-01-01は木曜
    wd = wd.astype(np.int8)
    if asset == "fx":
        wd = np.where(wd >= 5, -1, wd).astype(np.int8)
    return wd


# {
#   "責務": {"_vol_series": "直近VOL_WINDOW本の対数変化の標準偏差(今の足を含む)を返す"},
#   "引数": {"agg": "aggregateの結果"},
#   "戻り値": {"r,sd": "対数の変化と標準偏差(窓が欠けるとNaN)"}
# }
def _vol_series(agg: dict):
    r = m.log_returns(agg["k"], agg["c"])
    sd = pd.Series(r).rolling(VOL_WINDOW, min_periods=VOL_WINDOW).std().to_numpy()
    return r, sd


# {
#   "責務": {"fit_vol_threshold": "荒れの閾値(発見期間の標準偏差の中央値)を発見期間の値だけで決める"},
#   "処理": ["足の開始が発見の始め以後、足の終わりが発見の終わり以前の足の標準偏差の中央値"],
#   "引数": {"agg": "aggregateの結果", "d0": "発見の始め(ms)", "d1": "発見の終わり(ms、含まない)"},
#   "戻り値": {"thr": "中央値(値がなければNaN)"}
# }
def fit_vol_threshold(agg: dict, d0: int, d1: int) -> float:
    _, sd = _vol_series(agg)
    ok = (agg["t"] >= d0) & (agg["t"] + agg["step_ms"] <= d1) & np.isfinite(sd)
    return float(np.median(sd[ok])) if ok.any() else float("nan")


# {
#   "責務": {"regime_labels": "各足(今の足)の局面の値を、今の足の終わりまでの値だけで作る"},
#   "処理": ["荒れ: 直近20本の標準偏差が閾値より大きいか", "大きな動き: 今の足の変化の絶対値が直近20本の標準偏差の2倍を超えるか",
#            "時間帯・曜日: 判断の時刻(今の足の終わり)のUTC", "区間の位置: 直近60本の高値・安値のレンジの中の終値の位置を、1/3と2/3で3区分",
#            "決められない足(窓が足りない・FXの土日)は-1。後の足の値は使わない(後方の窓だけ)"],
#   "引数": {"agg": "aggregateの結果", "asset": "'fx'か'crypto'", "vol_thr": "荒れの閾値(発見期間で決めた値)"},
#   "戻り値": {"labels": "{局面名: (int8配列, 値の名前のリスト)}"}
# }
def regime_labels(agg: dict, asset: str, vol_thr: float) -> dict:
    r, sd = _vol_series(agg)
    n = len(r)
    vol = np.full(n, -1, dtype=np.int8)
    ok = np.isfinite(sd)
    vol[ok] = (sd[ok] > vol_thr).astype(np.int8)
    jump = np.full(n, -1, dtype=np.int8)
    ok = np.isfinite(sd) & np.isfinite(r)
    jump[ok] = (np.abs(r[ok]) > JUMP_MULT * sd[ok]).astype(np.int8)
    decision = agg["t"] + agg["step_ms"]
    hi = pd.Series(agg["h"]).rolling(RANGE_WINDOW, min_periods=RANGE_WINDOW).max().to_numpy()
    lo = pd.Series(agg["l"]).rolling(RANGE_WINDOW, min_periods=RANGE_WINDOW).min().to_numpy()
    pos = np.full(n, -1, dtype=np.int8)
    ok = np.isfinite(hi) & np.isfinite(lo) & (hi > lo)
    frac = np.where(ok, (agg["c"] - lo) / np.where(ok, hi - lo, 1.0), 0.0)
    pos[ok] = np.digitize(frac[ok], [1 / 3, 2 / 3]).astype(np.int8)
    nw = FAMILY_SIZES[asset]["weekday"]
    return {
        "vol": (vol, VALUE_NAMES["vol"]),
        "jump": (jump, VALUE_NAMES["jump"]),
        "session": (session_bucket(decision), VALUE_NAMES["session"]),
        "weekday": (weekday_bucket(decision, asset), VALUE_NAMES["weekday"][:nw]),
        "range": (pos, VALUE_NAMES["range"]),
    }


# {
#   "責務": {"transition_index": "遷移の「今の足」の位置を返す(multi_tf_scan.transitionsと同じ条件)"},
#   "引数": {"code": "状態", "k": "足の番号", "t": "足の開始ms", "start_ms": "期間の始め", "end_ms": "期間の終わり(含まない)", "step_ms": "足の長さ"},
#   "戻り値": {"idx": "今の足の位置(int64配列)。次の足はidx+1"}
# }
def transition_index(code, k, t, start_ms: int, end_ms: int, step_ms: int) -> np.ndarray:
    if len(code) < 2:
        return np.empty(0, np.int64)
    ok = (
        (code[:-1] >= 0)
        & (code[1:] >= 0)
        & (np.diff(k) == 1)
        & (t[:-1] >= start_ms)
        & (t[1:] + step_ms <= end_ms)
    )
    return np.flatnonzero(ok).astype(np.int64)


# {
#   "責務": {"_mi_tables": "形(M,K,K)の件数表から相互情報量(ビット)を一括で出す(空の表は0)"},
#   "引数": {"s": "件数表"},
#   "戻り値": {"mi": "形(M,)"}
# }
def _mi_tables(s) -> np.ndarray:
    s = s.astype(np.float64)
    tot = s.sum(axis=(1, 2), keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = s / tot
        pa = p.sum(axis=2, keepdims=True)
        pb = p.sum(axis=1, keepdims=True)
        term = np.where(p > 0, p * np.log2(p / (pa * pb)), 0.0)
    return np.nan_to_num(term.sum(axis=(1, 2)))


# {
#   "責務": {"regime_null_multi": "複数の局面の族を、同じシフトで一度に数え、局面の値ごとに循環シフト帰無でp値を出す"},
#   "処理": ["次の状態の系列bを循環シフトし、今の状態aと局面は動かさない(局面の値ごとの表の中でaとbの対応だけが壊れる)",
#            "全族の局面を1つの合成の番号にして1回で数え、族ごとに他の族の軸を足し合わせて表にする(族ごとに数え直すより速い。結果は同じ)",
#            "ずらし量はsqrt(全件数)以上n-sqrt(n)以下。取れる量が回数以下なら全部を1回ずつ数える(段階1と同じ)",
#            "局面の値ごとにp=(1+帰無が以上の数)/(1+回数)。帰無が以上の数がceil(5%*(1+回数))に達した値は、その時点で打ち切る",
#            "件数がMIN_N未満・状態が1つの値・wantがFalseの値はp=1(検定しない、ran=False)",
#            "乱数の消費は種だけで決まる(再現する)"],
#   "引数": {"a": "今の状態", "b": "次の状態", "regs": "族ごとの局面の値(int8配列のリスト、-1は無効)", "K": "状態数",
#            "Vs": "族ごとの値の数", "perms": "回数", "seed": "乱数の種",
#            "wants": "族ごとの検定する値の真偽リスト(Noneなら条件を満たす全部)"},
#   "戻り値": {"outs": "族ごとの、局面の値ごとのdictのリスト(n, mi, p, done, ran, table)"}
# }
def regime_null_multi(a, b, regs, K: int, Vs, perms: int, seed: int, wants=None) -> list:
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    n = len(a)
    nf = len(Vs)
    regs = [np.asarray(x, dtype=np.int64) for x in regs]
    radix = [v + 1 for v in Vs]  # 無効は各族の最後の入れ物
    combo = np.zeros(n, dtype=np.int64)
    for f in range(nf):
        combo = combo * radix[f] + np.where(regs[f] >= 0, regs[f], Vs[f])
    nb = int(np.prod(radix))
    ak = (combo * K * K + a * K).astype(np.int32)
    shape = tuple(radix) + (K, K)

    # 合成の表(1回分)から族ごとの表(V+1,K,K)を取り出す
    def marginals(full):
        res = []
        for f in range(nf):
            axes = tuple(i for i in range(nf) if i != f)
            res.append(full.reshape(shape).sum(axis=axes) if axes else full.reshape(shape))
        return res

    base = marginals(np.bincount(ak + b.astype(np.int32), minlength=nb * K * K))
    outs = []
    active = []
    for f in range(nf):
        out = []
        for v in range(Vs[f]):
            T = base[f][v]
            sub = regs[f] == v
            nv = int(T.sum())
            ok = nv >= MIN_N and len(np.unique(a[sub])) >= 2 and len(np.unique(b[sub])) >= 2
            if wants is not None:
                ok = ok and bool(wants[f][v])
            out.append({"n": nv, "mi": m.mi_bits(T), "p": 1.0, "done": 0, "ran": False, "table": T})
            if ok:
                active.append((f, v))
        outs.append(out)
    if not active or n < 4:
        return outs
    lo = max(2, math.ceil(math.sqrt(n)))
    hi = n - lo
    if hi < lo:
        return outs
    rng = np.random.default_rng(seed)
    b2 = np.concatenate([b, b]).astype(np.int32)
    if hi - lo + 1 <= perms:
        shifts = np.arange(lo, hi + 1)
    else:
        shifts = rng.integers(lo, hi + 1, size=perms)
    total = len(shifts)
    stop_ge = math.ceil(m.Q_FDR * (1 + total))
    ge = {fv: 0 for fv in active}
    done_v = {}
    done = 0
    open_vals = list(active)
    while done < total and open_vals:
        mm = min(100, total - done)
        blocks = [np.empty((mm, Vs[f] + 1, K, K), dtype=np.int64) for f in range(nf)]
        for i in range(mm):
            sh = int(shifts[done + i])
            tabs = marginals(np.bincount(ak + b2[sh : sh + n], minlength=nb * K * K))
            for f in range(nf):
                blocks[f][i] = tabs[f]
        done += mm
        for f, v in list(open_vals):
            null = _mi_tables(blocks[f][:, v])
            ge[(f, v)] += int(np.sum(null >= outs[f][v]["mi"] - 1e-12))
            if ge[(f, v)] >= stop_ge:
                done_v[(f, v)] = done
                open_vals.remove((f, v))
    for f, v in active:
        d = done_v.get((f, v), done)
        outs[f][v]["p"] = float((1 + ge[(f, v)]) / (1 + d))
        outs[f][v]["done"] = d
        outs[f][v]["ran"] = True
    return outs


# {
#   "責務": {"regime_null_test": "1つの局面の族について、局面の値ごとに循環シフト帰無でp値を出す(regime_null_multiの1族版)"},
#   "引数": {"a": "今の状態", "b": "次の状態", "reg": "局面の値(int8、-1は無効)", "K": "状態数", "V": "局面の値の数",
#            "perms": "回数", "seed": "乱数の種", "want": "検定する値の真偽配列(Noneなら条件を満たす全部)"},
#   "戻り値": {"out": "局面の値ごとのdictのリスト(n, mi, p, done, ran, table)"}
# }
def regime_null_test(a, b, reg, K: int, V: int, perms: int, seed: int, want=None) -> list:
    return regime_null_multi(a, b, [reg], K, [V], perms, seed, None if want is None else [want])[0]


# {
#   "責務": {"finalize_regime": "全単位を1つの族としてBH補正し、判定をつける"},
#   "処理": ["判定に使えない単位はp=1として族に入れる(試した数は全単位)", "発見でq<=5%を有意とする",
#            "発見で有意な単位の確認のp値をBH補正し、q<=5%かつ同じ向きかつ確認の費用後がプラスなら合格"],
#   "引数": {"units": "各単位のdict(judged, p_disc, p_conf, same_direction, net_bp)。q_disc・q_conf・sig_disc・verdictを書き足す"},
#   "戻り値": {"summary": "dict(trials, judged, discovery_significant, passed)"}
# }
def finalize_regime(units: list) -> dict:
    p = np.array([u["p_disc"] if u["judged"] else 1.0 for u in units], dtype=np.float64)
    q = m.bh_adjust(p)
    for u, qq in zip(units, q):
        u["q_disc"] = float(qq)
        u["sig_disc"] = bool(u["judged"] and qq <= m.Q_FDR)
        u["q_conf"] = None
    sig = [u for u in units if u["sig_disc"] and u.get("p_conf") is not None]
    if sig:
        qc = m.bh_adjust(np.array([u["p_conf"] for u in sig], dtype=np.float64))
        for u, x in zip(sig, qc):
            u["q_conf"] = float(x)
    passed = 0
    for u in units:
        if not u["judged"]:
            u["verdict"] = "reference"
        elif not u["sig_disc"]:
            u["verdict"] = "fail"
        elif (
            u["q_conf"] is not None
            and u["q_conf"] <= m.Q_FDR
            and u["same_direction"]
            and u["net_bp"] > 0
        ):
            u["verdict"] = "pass"
            passed += 1
        else:
            u["verdict"] = "discovery_only"
    return {
        "trials": len(units),
        "judged": sum(u["judged"] for u in units),
        "discovery_significant": sum(u["sig_disc"] for u in units),
        "passed": passed,
    }


# {
#   "責務": {"_state_dir": "状態ごとの次の足の平均(bp)の符号(向き)を、発見の部分集合から決める"},
#   "引数": {"a": "今の状態", "x": "次の足の変化(bp)", "K": "状態数"},
#   "戻り値": {"direction": "各状態の向き(-1,0,1)"}
# }
def _state_dir(a, x, K: int) -> np.ndarray:
    if len(a) == 0:
        return np.zeros(K)
    cn = np.bincount(a, minlength=K)
    cm = np.bincount(a, weights=x, minlength=K) / np.maximum(cn, 1)
    return np.sign(cm)


# {
#   "責務": {"_regime_pnl": "局面の値ごとに、発見で決めた向きを確認で測った費用後の損益を出す"},
#   "処理": ["渡す標本は損益用(次の足の状態では絞らないnext_bar_index)", "向きは発見の部分集合で、今の状態ごとの次の足の平均の符号", "確認の部分集合で 向き×次の足の変化(bp) − 往復費用 の平均",
#            "1取引の円=元手×損益(bp)/1万。1年の円=取引数/確認の年数×1取引の円(複利なし)"],
#   "引数": {"ad,xd,rd": "発見の今の状態・次の変化(bp)・局面", "ac,xc,rc": "確認の同じもの", "K,V": "状態数・局面の値の数",
#            "v": "局面の値", "years": "確認期間の年数"},
#   "戻り値": {"res": "dict(n_trades, gross_bp, net_bp, yen_per_trade, yen_per_year)"}
# }
def _regime_pnl(ad, xd, rd, ac, xc, rc, K: int, v: int, years: float) -> dict:
    sd = rd == v
    direction = _state_dir(ad[sd], xd[sd], K)
    sc = rc == v
    d = direction[ac[sc]]
    x = xc[sc]
    traded = d != 0
    nt = int(traded.sum())
    gross = float((d[traded] * x[traded]).mean()) if nt else 0.0
    net = gross - m.COST_BP if nt else 0.0
    ypt = m.RULE_CAPITAL_YEN * net / 1e4
    return {
        "n_trades": nt,
        "gross_bp": gross,
        "net_bp": net,
        "yen_per_trade": float(ypt),
        "yen_per_year": float(ypt * nt / years) if years > 0 else 0.0,
    }


# {
#   "責務": {"_same_direction": "発見の部分集合の最大残差のセルが、確認でも同じ向きで件数30以上か"},
#   "引数": {"Td": "発見の件数表", "Tc": "確認の件数表"},
#   "戻り値": {"res": "dict(top, same_direction, conf_count, conf_resid)"}
# }
def _same_direction(Td, Tc) -> dict:
    tc = m.top_cell(Td)
    if tc is None:
        return {"top": None, "same_direction": False, "conf_count": 0, "conf_resid": 0.0}
    i, j, res = tc
    n = Tc.sum()
    exp = Tc[i].sum() * Tc[:, j].sum() / n if n else 0.0
    cres = (Tc[i, j] - exp) / math.sqrt(exp) if exp > 0 else 0.0
    return {
        "top": {"from": i, "to": j, "resid": res},
        "same_direction": bool(Tc[i, j] >= m.MIN_CELL and cres * res > 0),
        "conf_count": int(Tc[i, j]),
        "conf_resid": float(cres),
    }


# {
#   "責務": {"evaluate_cell": "1セルを局面で分け、各単位の発見・確認の検定と損益を出す(BH補正前)"},
#   "処理": ["段階1と同じ区切り(発見だけで決める)で状態を作る", "荒れの閾値は発見期間だけで決める",
#            "局面ごとに、発見の遷移を局面の値で分けて循環シフト帰無を行う",
#            "費用後の損益は遷移検定と別の標本(次の足の状態で絞らない)で測る",
#            "確認の検定は、発見でp<=5%(BH補正後の有意の必要条件)かつ両期間とも件数30以上の単位だけに行う"],
#   "引数": {"agg": "aggregateの結果", "asset": "資産", "rep": "持ち方", "bounds": "(発見始,発見終,確認始,確認終)ms",
#            "perms": "回数", "seed": "セルごとの乱数の種", "cell_key": "セルの名前"},
#   "戻り値": {"units": "単位のdictのリスト", "meta": "閾値など"}
# }
def evaluate_cell(agg: dict, asset: str, rep: str, bounds, perms: int, seed: int, cell_key: str):
    d0, d1, c0, c1 = bounds
    k, t, step = agg["k"], agg["t"], agg["step_ms"]
    r = m.log_returns(k, agg["c"])
    z = m.standardize(r)
    edges = m.fit_edges(rep, r, z, t + step <= d1)
    K = m.n_states(rep, edges)
    code = m.state_codes(rep, r, z, edges)
    thr = fit_vol_threshold(agg, d0, d1)
    labels = regime_labels(agg, asset, thr)
    nxt = np.r_[r[1:], np.nan] * 1e4
    idx_d = transition_index(code, k, t, d0, d1, step)
    idx_c = transition_index(code, k, t, c0, c1, step)
    ad, bd = code[idx_d].astype(np.int64), code[idx_d + 1].astype(np.int64)
    ac, bc = code[idx_c].astype(np.int64), code[idx_c + 1].astype(np.int64)
    # 損益用の標本(次の足の状態では絞らない)
    pd_i = m.next_bar_index(code, r, k, t, d0, d1, step)
    pc_i = m.next_bar_index(code, r, k, t, c0, c1, step)
    pad, pxd = code[pd_i].astype(np.int64), nxt[pd_i]
    pac, pxc = code[pc_i].astype(np.int64), nxt[pc_i]
    years = (c1 - c0) / (365.25 * 86400000)
    units = []
    names_of = {f: labels[f][1] for f in FAMILIES}
    Vs = [len(names_of[f]) for f in FAMILIES]
    rds = [labels[f][0][idx_d].astype(np.int64) for f in FAMILIES]
    rcs = [labels[f][0][idx_c].astype(np.int64) for f in FAMILIES]
    prd = [labels[f][0][pd_i].astype(np.int64) for f in FAMILIES]
    prc = [labels[f][0][pc_i].astype(np.int64) for f in FAMILIES]
    judged_all = []
    for fi in range(len(FAMILIES)):
        V = Vs[fi]
        nd = np.bincount(np.where(rds[fi] >= 0, rds[fi], V), minlength=V + 1)
        nc = np.bincount(np.where(rcs[fi] >= 0, rcs[fi], V), minlength=V + 1)
        judged_all.append([is_judged(int(nd[v]), int(nc[v]), K) for v in range(V)])
    # 全族を同じシフトで数える(速い)。確認は、発見でp<=5%の単位だけを検定する
    cseed = m.unit_seed(seed, f"{cell_key}|regime")
    disc_all = regime_null_multi(ad, bd, rds, K, Vs, perms, cseed, judged_all)
    want_all = [
        [judged_all[fi][v] and disc_all[fi][v]["p"] <= m.Q_FDR for v in range(Vs[fi])]
        for fi in range(len(FAMILIES))
    ]
    conf_all = regime_null_multi(ac, bc, rcs, K, Vs, perms, cseed + 1, want_all)
    for fi, fam in enumerate(FAMILIES):
        names, V = names_of[fam], Vs[fi]
        judged, disc, conf = judged_all[fi], disc_all[fi], conf_all[fi]
        for v in range(V):
            sd = _same_direction(disc[v]["table"], conf[v]["table"])
            pnl = _regime_pnl(pad, pxd, prd[fi], pac, pxc, prc[fi], K, v, years)
            units.append(
                {
                    "key": f"{cell_key}|{fam}={names[v]}",
                    "cell": cell_key,
                    "family": fam,
                    "value": names[v],
                    "judged": judged[v],
                    "n_disc": disc[v]["n"],
                    "n_conf": conf[v]["n"],
                    "mi_disc": disc[v]["mi"],
                    "mi_conf": conf[v]["mi"],
                    "p_disc": disc[v]["p"],
                    "p_conf": conf[v]["p"] if conf[v]["ran"] else None,
                    "n_null_disc": disc[v]["done"],
                    "n_null_conf": conf[v]["done"],
                    "same_direction": sd["same_direction"],
                    "top_cell": sd["top"],
                    "conf_cell_count": sd["conf_count"],
                    "conf_cell_resid": sd["conf_resid"],
                    **pnl,
                }
            )
    return units, {"vol_threshold": thr, "K": K}


# {
#   "責務": {"load_population": "段階1のJSONから、発見で補正後に有意だったセルの一覧を読む"},
#   "引数": {"path": "段階1のJSON"},
#   "戻り値": {"cells": "[(資産, 銘柄, 足, 持ち方)]の一覧(JSONの順)"}
# }
def load_population(path: str) -> list:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return [(u["asset"], u["symbol"], u["frame"], u["rep"]) for u in d["units"] if u["sig_disc"]]


# {
#   "責務": {"summarize": "局面ごとの合格件数などの表を作る"},
#   "引数": {"units": "finalize_regime後の単位"},
#   "戻り値": {"tables": "dict(by_family, by_value, pass_positive_yen, regime_dependent_cells)"}
# }
def summarize(units: list) -> dict:
    by_fam = defaultdict(lambda: defaultdict(int))
    by_val = defaultdict(lambda: defaultdict(int))
    per_cell_fam = defaultdict(lambda: defaultdict(list))
    for u in units:
        for tab, key in ((by_fam, u["family"]), (by_val, f"{u['family']}={u['value']}")):
            tab[key]["trials"] += 1
            tab[key]["judged"] += int(u["judged"])
            tab[key]["discovery_significant"] += int(u["sig_disc"])
            tab[key]["passed"] += int(u["verdict"] == "pass")
            tab[key]["confirm_net_positive"] += int(u["judged"] and u["net_bp"] > 0)
        per_cell_fam[u["cell"]][u["family"]].append(u)
    dep = []
    for cell, fams in per_cell_fam.items():
        for fam, us in fams.items():
            ps = [x["value"] for x in us if x["verdict"] == "pass"]
            others = [x["value"] for x in us if x["judged"] and x["verdict"] != "pass"]
            if ps and others:
                dep.append({"cell": cell, "family": fam, "pass": ps, "not_pass": others})
    return {
        "by_family": {k: dict(v) for k, v in by_fam.items()},
        "by_value": {k: dict(v) for k, v in by_val.items()},
        "pass_positive_yen": sum(
            1 for u in units if u["verdict"] == "pass" and u["yen_per_year"] > 0
        ),
        "regime_dependent_cells": dep,
    }


# {
#   "責務": {"run": "母集合の全セルを局面で分けて検定し、結果のdictを返す"},
#   "処理": ["銘柄ごとに1分足を読み(確認の終わりは保留以前)、足ごとに集約する", "各セルをevaluate_cellで評価", "全単位をfinalize_regimeでBH補正する"],
#   "引数": {"args": "解析済みの引数"},
#   "戻り値": {"result": "出力JSONにするdict"}
# }
def run(args) -> dict:
    cells = load_population(args.source)
    population = len(cells)
    if args.limit_cells:
        cells = cells[: args.limit_cells]
    db = m.open_readonly(args.db)
    hold = m.to_ms(m.HOLD_OUT)
    c0 = m.to_ms(m.CONF_START)
    c1 = min(m.to_ms(args.conf_end), hold)
    groups = defaultdict(list)
    for asset, sym, fr, rep in cells:
        groups[(asset, sym)].append((fr, rep))
    units = []
    metas = {}
    max_read = 0
    for (asset, sym), items in groups.items():
        cfg = m.ASSETS[asset]
        d0, d1 = m.to_ms(cfg["disc_start"]), m.to_ms(cfg["disc_end"])
        t0 = time.time()
        ts, o, h, lo, c = m.load_minutes(db, asset, sym, d0, c1)
        max_read = max(max_read, int(ts.max()) if len(ts) else 0)
        print(
            f"[load] {asset}/{sym} {len(ts)} rows {time.time() - t0:.1f}s",
            file=sys.stderr,
            flush=True,
        )
        aggs = {}
        for fr, rep in items:
            if fr not in aggs:
                aggs[fr] = m.aggregate(
                    ts, o, h, lo, c, m.FRAMES[fr], m.DAY_OFFSET_MIN if fr == "1d" else 0
                )
            ckey = f"{asset}/{sym}/{fr}/{rep}"
            t1 = time.time()
            us, meta = evaluate_cell(
                aggs[fr],
                asset,
                rep,
                (d0, d1, c0, c1),
                args.perms,
                m.unit_seed(args.seed, ckey),
                ckey,
            )
            for u in us:
                u.update({"asset": asset, "symbol": sym, "frame": fr, "rep": rep})
            units.extend(us)
            metas[ckey] = meta
            print(f"[cell] {ckey} {time.time() - t1:.1f}s", file=sys.stderr, flush=True)
    summary = finalize_regime(units)
    tables = summarize(units)
    top = sorted(
        (u for u in units if u["verdict"] == "pass"),
        key=lambda u: (u["q_conf"], u["q_disc"]),
    )
    return {
        "design": "docs/verification/20261214-multi-tf-regime-preregistration.md",
        "source": args.source,
        "holdout_not_read_from": m.HOLD_OUT,
        "max_minute_read_ms": max_read,
        "max_minute_read_utc": (
            pd.Timestamp(max_read, unit="ms", tz="UTC").isoformat() if max_read else None
        ),
        "seed": args.seed,
        "perms": args.perms,
        "null": "次の状態の系列の循環シフト(局面は動かさない)。段階1と同じ設定",
        "population_cells": population,
        "evaluated_cells": len(cells),
        "regime_definitions": {
            "vol": f"直近{VOL_WINDOW}本の対数変化の標準偏差(今の足を含む)が発見期間の中央値より大きいか(閾値は発見期間のみ)",
            "jump": f"今の足の変化の絶対値が直近{VOL_WINDOW}本の標準偏差の{JUMP_MULT}倍を超えるか",
            "session": "判断の時刻(今の足の終わり)のUTC時刻: 東京0-7・ロンドン7-13・NY13-21・その他21-24",
            "weekday": "判断の時刻のUTC曜日。FXは月〜金(土日は無効)、暗号資産は7区分",
            "range": f"直近{RANGE_WINDOW}本の高値・安値のレンジの中の終値の位置を1/3・2/3で3区分",
        },
        "family_sizes": FAMILY_SIZES,
        "tried_units": summary["trials"],
        "bh_family_size": summary["trials"],
        "summary": summary,
        "tables": tables,
        "top_passed": top[:20],
        "cell_meta": metas,
        "min_n": MIN_N,
        "fdr": m.Q_FDR,
        "cost": f"往復{m.COST_BP}bp、元手{m.RULE_CAPITAL_YEN}円、倍率1、複利なし(段階1と同じ)",
        "units": units,
    }


# {
#   "責務": {"parse_args": "コマンドの引数を読む"},
#   "引数": {"argv": "引数のリスト"},
#   "戻り値": {"args": "解析結果"}
# }
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", default=DEFAULT_SOURCE)
    ap.add_argument("--conf-end", default=m.CONF_END)
    ap.add_argument("--perms", type=int, default=m.DEFAULT_PERMS)
    ap.add_argument("--seed", type=int, default=m.DEFAULT_SEED)
    ap.add_argument("--db", default=m.DEFAULT_DB)
    ap.add_argument("--limit-cells", type=int, default=0, help="試走用。母集合の先頭だけ")
    ap.add_argument("--out-json", default=DEFAULT_OUT)
    a = ap.parse_args(argv)
    if m.to_ms(a.conf_end) > m.to_ms(m.HOLD_OUT):
        ap.error(f"確認の終わりは{m.HOLD_OUT}以前にしてください(保留は読みません)")
    return a


# {
#   "責務": {"main": "局面分割を実行してJSONを書き出す"},
#   "引数": {"argv": "引数のリスト"},
#   "戻り値": {"code": "終了コード(0=成功、2=既存ファイルがあり中止)"},
#   "副作用": ["--out-jsonのファイルを書く(既存なら書かずに失敗する)"]
# }
def main(argv=None) -> int:
    args = parse_args(argv)
    out = Path(args.out_json)
    if out.exists():
        print(f"既存のファイルを上書きしません: {out}", file=sys.stderr)
        return 2
    res = run(args)
    if not m.write_new(out, json.dumps(res, ensure_ascii=False)):
        print(f"既存のファイルを上書きしません: {out}", file=sys.stderr)
        return 2
    print(json.dumps(res["summary"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
