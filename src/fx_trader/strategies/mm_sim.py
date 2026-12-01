# {
#   "責務": {
#     "mm_sim": "GMO現物の約定の列(板の履歴は無い)を1件ずつ歩き、板貼り(マーケットメイク)の指値の約定・在庫・損益を、保守的な約定モデルで再現する純粋関数の集まり"
#   },
#   "補足": [
#     "約定モデル(板が無いので代理): 自分の買い指値(価格b)は、反映された後の『売り手主導の約定の価格がb未満』で、その行の数量まで約定する(bより上の買いは全て食われた後なので。行の数量が掃引の自分の取り分の上限)。価格がbと同じ約定は、前に並ぶ待ち(queue_mult×平均の約定数量。先頭の時は0)を消した後の残りだけ約定する。queue_mult=infなら同価格は約定しない(最も保守的)。売りは対称",
#     "基準価格: 直近の買い手主導の約定価格と売り手主導の約定価格の中間。買い手主導の最後の価格を売り気配、売り手主導の最後の価格を買い気配の代理にする",
#     "遅延: 判断はstep_s秒ごとの格子の時刻gに、g以前に分かる情報(約定・秒足は1秒遅れ)だけで行い、g+latency_s秒の後から約定の判定に効く(取消も同じ遅れ。取消が遅れる間の古い指値は約定しうる)",
#     "在庫: 現物は空売りできないので、目標の在庫(基準)を持ち、その周りの相対在庫(±inv_max個)で測る。損益は基準の在庫の値動きを除いた、相対在庫の損益(現金+相対在庫×基準価格)",
#     "毒性の回避: Binanceの窓(1・5・10・30秒)の変化÷直近1時間の変動(z)の符号つき最大が閾値を超えたら、危険な側(上がるなら売り、下がるなら買い)の指値を引く(pull)、両側の価格をzに比例してずらす(shift)、危険な向きの在庫を成行で縮める(unwind)",
#     "費用: メイカーは手数料率maker_fee(負=還元)、成行はtaker_fee。成行の価格は、遅延後の最初の同じ向きの約定の価格(スプレッドを払う。研究の他の部品と同じ規約)",
#     "限界: 板の深さ・待ち行列・自分の注文の影響・実際のキャンセルの遅れが無い。docs/features/market-making.md に保守度の議論を書く"
#   ]
# }
from dataclasses import astuple, dataclass, fields

import numpy as np
from numba import njit

# 取引日の境界(日本時間7:00)を、UTCの+2時間ずらして日に割る(integration/streams.py と同じ)
_DAY_SHIFT_MS = 2 * 3_600_000
_DAY_MS = 86_400_000


# {
#   "責務": {"MMParams": "板貼りの設定(仕様v1の既定値。結果を見て決め打ちにしない)"},
#   "フィールド": {
#     "delta_bp": "基準価格から指値を置く距離(bp)", "skew_bp": "在庫が上限の時に、買いを遠ざけ売りを近づける量(bp)。在庫に比例",
#     "inv_max": "相対在庫の上限(個。1個=lot_q)", "latency_s": "判断から反映までの遅れ(秒)", "step_s": "判断の間隔(秒)",
#     "requote_bp": "この幅(bp)以上ずれたら出し直す(未満なら今の指値を残して待ち順を守る)",
#     "maker_fee": "メイカーの手数料率(負=還元)", "taker_fee": "テイカーの手数料率",
#     "queue_mult": "先頭でない指値の前の待ち(平均の約定数量の倍)。infで同価格は約定しない", "ttl_s": "指値の寿命(秒)。0なら無し。過ぎたら出し直す",
#     "tox_thr": "毒性の閾値z。0なら回避なし", "tox_pull_s": "引いたまま待つ秒数", "tox_shift": "両側を動かす量(bp/z)。0なら無し",
#     "tox_unwind_thr": "危険な向きの在庫を成行で縮める閾値z。0なら無し", "stale_s": "在庫を持ち続ける上限(秒)。過ぎたら成行で縮める。0なら無し", "min_spread_bp": "直近の買い手主導と売り手主導の約定価格の差(スプレッドの代理、bp)がこれ未満なら両側を引く。0なら無し"
#   }
# }
@dataclass(frozen=True)
class MMParams:
    delta_bp: float = 2.0
    skew_bp: float = 1.0
    inv_max: float = 3.0
    latency_s: float = 0.5
    step_s: float = 0.5
    requote_bp: float = 0.5
    maker_fee: float = -0.0001
    taker_fee: float = 0.0005
    queue_mult: float = 3.0
    ttl_s: float = 0.0
    tox_thr: float = 0.0
    tox_pull_s: float = 5.0
    tox_shift: float = 0.0
    tox_unwind_thr: float = 0.0
    stale_s: float = 0.0
    min_spread_bp: float = 0.0

    # {
    #   "責務": {"to_array": "numba用の数値配列にする(フィールドの順)"},
    #   "戻り値": "float64の配列"
    # }
    def to_array(self) -> np.ndarray:
        return np.array(astuple(self), dtype=np.float64)

    @staticmethod
    def names() -> list[str]:
        return [f.name for f in fields(MMParams)]


# {
#   "責務": {"MMResult": "再現の結果(約定ごとの配列と、行ごとの現金・在庫)"},
#   "フィールド": {
#     "cash": "約定の行ごとの現金", "inv": "行ごとの相対在庫(基準単位)", "ref": "行ごとの基準価格",
#     "fills": "約定の記録(行番号, 向き+1買い/-1売り, 価格, 数量, メイカーなら1)の2次元配列",
#     "counts": "dict(出し直し, 取消, 成行)"
#   }
# }
@dataclass
class MMResult:
    cash: np.ndarray
    inv: np.ndarray
    ref: np.ndarray
    fills: np.ndarray
    counts: dict


# {
#   "責務": {"bn_toxicity": "Binanceの1秒の終値から、秒ごとの毒性の得点z(符号つき。窓の変化÷直近1時間の変動のうち絶対値が最大のもの)を作る"},
#   "引数": {"close": "1秒ごとの終値", "windows": "窓(秒)", "vol_window": "変動を測る長さ(秒)"},
#   "戻り値": "秒ごとのz。z[s]は秒sの終値までで決まる(未来を使わない)"
# }
def bn_toxicity(close, windows=(1, 5, 10, 30), vol_window=3600) -> np.ndarray:
    lp = np.log(np.asarray(close, dtype=np.float64))
    n = len(lp)
    r = np.zeros(n)
    r[1:] = np.diff(lp)
    c2 = np.concatenate([[0.0], np.cumsum(r * r)])
    idx = np.arange(1, n + 1)
    lo = np.maximum(idx - vol_window, 0)
    sig1 = np.sqrt((c2[idx] - c2[lo]) / np.maximum(idx - lo, 1))
    sig1 = np.maximum(sig1, 1e-5)  # 動きが無い時間の割り算を避ける下限(0.1bp/秒)
    z = np.zeros(n)
    for w in windows:
        d = np.zeros(n)
        d[w:] = lp[w:] - lp[:-w]
        zw = d / (sig1 * np.sqrt(w))
        z = np.where(np.abs(zw) > np.abs(z), zw, z)
    return z


# {
#   "責務": {"quote_at": "ある時刻の、基準価格・在庫・毒性の得点から、買いと売りの指値(価格と数量)を決める。シミュレータと運用の部品(mm_engine)が同じ関数を使う"},
#   "引数": {"lbv/lsv": "直近の買い手主導・売り手主導の約定価格", "lot": "1個の数量", "iv": "相対在庫", "z": "毒性の得点(秒足の1秒遅れ)",
#            "g": "判断の時刻(秒)", "pull_b/pull_a": "買い・売りを引いている期限(秒)", "p": "MMParamsの配列", "tick": "刻み"},
#   "戻り値": "(基準価格, 買い価格, 買い数量, 売り価格, 売り数量, 新しい引き期限(買い), 新しい引き期限(売り))。価格0は引く(出さない)",
#   "補足": "要点: 在庫が上限なら、その側は出さない。毒性zが閾値を超えたら、危険な側(上がるなら売り)を引く。売り気配以上の買い・買い気配以下の売りは置かない(post-only)"
# }
@njit(cache=True)
def quote_at(lbv, lsv, lot, iv, z, g, pull_b, pull_a, p, tick):
    delta, skew, inv_max = p[0], p[1], p[2]
    tthr, tpull, tshift, min_sp = p[10], p[11], p[12], p[15]
    ref = 0.5 * (lbv + lsv)
    capq = inv_max * lot
    x = iv / capq
    if tthr > 0:
        if z >= tthr:
            pull_a = g + tpull  # 上がる: 売りが危険
        if z <= -tthr:
            pull_b = g + tpull
    sh = 0.0
    if tshift > 0:
        sh = tshift * min(max(z, -5.0), 5.0)
    hb = max(delta + skew * x, 0.0)
    ha = max(delta - skew * x, 0.0)
    bpx = np.floor(ref * (1.0 + (sh - hb) / 1e4) / tick) * tick
    apx = np.ceil(ref * (1.0 + (sh + ha) / 1e4) / tick) * tick
    bpx = min(bpx, lbv - tick)
    apx = max(apx, lsv + tick)
    bq = min(lot, capq - iv)
    aq = min(lot, iv + capq)
    if bq < 0.01 * lot or g < pull_b:
        bpx = 0.0
        bq = 0.0
    if aq < 0.01 * lot or g < pull_a:
        apx = 0.0
        aq = 0.0
    if (
        min_sp > 0 and (lbv - lsv) / ref * 1e4 < min_sp
    ):  # スプレッドが狭い時は、取り分が薄いので出さない
        bpx = 0.0
        bq = 0.0
        apx = 0.0
        aq = 0.0
    return ref, bpx, bq, apx, aq, pull_b, pull_a


# {
#   "責務": {"_run": "約定の列を1件ずつ歩く本体(numba)。判断は格子の時刻、約定の判定は行ごと"},
#   "引数": {"t": "約定の時刻(秒、昇順)", "px/sz/sd": "価格・数量・向き(+1買い手主導)", "lb/ls": "行ごとの直近の買い手主導・売り手主導の価格",
#            "lot_q": "行ごとの1個の数量", "tox_z/tox_t0": "毒性の得点と、その最初の秒", "p": "MMParamsの配列", "tick": "価格の刻み"},
#   "戻り値": "(現金, 在庫, 約定の配列, 約定数, 出し直し数, 取消数, 成行数)"
# }
@njit(cache=True)
def _run(t, px, sz, sd, lb, ls, lot_q, tox_z, tox_t0, p, tick):
    n = len(t)
    lat, step = p[3], p[4]
    req_bp, mf, tf, qmult, ttl = p[5], p[6], p[7], p[8], p[9]
    tthr, tshift, tunw, stale = p[10], p[12], p[13], p[14]
    avg_sz = 0.0
    for i in range(n):
        avg_sz += sz[i]
    avg_sz = avg_sz / max(n, 1)
    cash_a = np.zeros(n)
    inv_a = np.zeros(n)
    fills = np.zeros((3 * n + 8, 5))
    nf = 0
    cash = 0.0
    inv = 0.0
    # 判断の状態
    g = t[0] + 1.0  # 最初の判断の時刻
    cur_bpx = 0.0  # 今の意図の買い価格(0=引いている)
    cur_apx = 0.0
    b_gen = 0
    a_gen = 0
    b_t = -1e18  # 今の買いの出した時刻
    a_t = -1e18
    last_inv_dec = 0.0
    pull_b = -1e18
    pull_a = -1e18
    inv_since = -1.0
    tk_side = 0  # 成行の待ち(+1買い/-1売り)
    tk_eff = 0.0
    tk_qty = 0.0
    n_re = 0
    n_ca = 0
    n_tk = 0
    # 判断の結果(反映の待ち行列): 時刻・買い価格・買い数量・売り価格・売り数量・世代
    cap = int((t[-1] - g) / step) + 4 if n > 0 else 0
    d_t = np.zeros(cap)
    d_bp = np.zeros(cap)
    d_bq = np.zeros(cap)
    d_ap = np.zeros(cap)
    d_aq = np.zeros(cap)
    d_bg = np.zeros(cap)
    d_ag = np.zeros(cap)
    nd = 0
    ld = 0  # 反映済みの判断の数
    live_bpx = 0.0
    live_bq = 0.0
    live_bqa = 0.0
    live_bgen = -1
    live_apx = 0.0
    live_aq = 0.0
    live_aqa = 0.0
    live_agen = -1
    kp = 0
    for i in range(n):
        ti = t[i]
        # 1) 反映の時刻がti以下の判断を全て作る
        while g + lat <= ti and nd < cap:
            while kp + 1 < n and t[kp + 1] <= g:
                kp += 1
            if t[kp] <= g and lb[kp] > 0 and ls[kp] > 0:
                lot = lot_q[kp]
                iv = inv_a[kp]
                s = int(g) - 1 - tox_t0
                z = 0.0
                if tthr > 0 or tshift > 0 or tunw > 0:
                    if s >= 0 and s < len(tox_z):
                        z = tox_z[s]
                ref, bpx, bq, apx, aq, pull_b, pull_a = quote_at(
                    lb[kp], ls[kp], lot, iv, z, g, pull_b, pull_a, p, tick
                )
                filled = iv != last_inv_dec
                last_inv_dec = iv
                # 出し直しの判定(価格が近ければ今の指値を残す)
                if bpx > 0:
                    if (
                        cur_bpx <= 0
                        or abs(bpx - cur_bpx) / ref * 1e4 >= req_bp
                        or filled
                        or (ttl > 0 and g - b_t >= ttl)
                    ):
                        cur_bpx = bpx
                        b_gen += 1
                        b_t = g
                        n_re += 1
                    else:
                        bpx = cur_bpx
                else:
                    if cur_bpx > 0:
                        n_ca += 1
                    cur_bpx = 0.0
                if apx > 0:
                    if (
                        cur_apx <= 0
                        or abs(apx - cur_apx) / ref * 1e4 >= req_bp
                        or filled
                        or (ttl > 0 and g - a_t >= ttl)
                    ):
                        cur_apx = apx
                        a_gen += 1
                        a_t = g
                        n_re += 1
                    else:
                        apx = cur_apx
                else:
                    if cur_apx > 0:
                        n_ca += 1
                    cur_apx = 0.0
                # 在庫の持ち越しの時間
                if abs(iv) < 0.01 * lot:
                    inv_since = -1.0
                elif inv_since < 0:
                    inv_since = g
                # 成行で縮める判断
                if tk_side == 0 and abs(iv) >= 0.01 * lot:
                    want = 0
                    if tunw > 0 and z <= -tunw and iv > 0:
                        want = -1
                    if tunw > 0 and z >= tunw and iv < 0:
                        want = 1
                    if stale > 0 and inv_since > 0 and g - inv_since >= stale:
                        want = -1 if iv > 0 else 1
                    if want != 0:
                        tk_side = want
                        tk_eff = g + lat
                        tk_qty = abs(iv)
                d_t[nd] = g + lat
                d_bp[nd] = bpx
                d_bq[nd] = bq
                d_ap[nd] = apx
                d_aq[nd] = aq
                d_bg[nd] = b_gen
                d_ag[nd] = a_gen
                nd += 1
            g += step
        # 2) 反映された最新の判断を、生きている指値に反映する
        while ld < nd and d_t[ld] <= ti:
            ld += 1
        if ld > 0:
            j = ld - 1
            # 買い
            if d_bp[j] <= 0:
                live_bq = 0.0
                live_bpx = 0.0
            elif int(d_bg[j]) != live_bgen:
                live_bgen = int(d_bg[j])
                live_bpx = d_bp[j]
                live_bq = d_bq[j]
                if live_bpx > ls[i] and ls[i] > 0:  # 売り気配の代理より上=先頭
                    live_bqa = 0.0
                elif qmult > 1e300:
                    live_bqa = 1e300
                else:
                    live_bqa = qmult * avg_sz
            else:
                live_bq = min(live_bq, d_bq[j])
            # 売り
            if d_ap[j] <= 0:
                live_aq = 0.0
                live_apx = 0.0
            elif int(d_ag[j]) != live_agen:
                live_agen = int(d_ag[j])
                live_apx = d_ap[j]
                live_aq = d_aq[j]
                if live_apx < lb[i] and lb[i] > 0:
                    live_aqa = 0.0
                elif qmult > 1e300:
                    live_aqa = 1e300
                else:
                    live_aqa = qmult * avg_sz
            else:
                live_aq = min(live_aq, d_aq[j])
        # 3) この約定で、指値が約定するか
        pi = px[i]
        si = sz[i]
        if sd[i] < 0 and live_bq > 0:  # 売り手主導=買い指値に当たる
            fq = 0.0
            if pi < live_bpx:
                fq = min(live_bq, si)  # その行の数量だけ(掃引の合計までしか自分の分は食われない)
            elif pi == live_bpx:
                if live_bqa > 0:
                    live_bqa -= si
                    if live_bqa < 0:
                        fq = min(live_bq, -live_bqa)
                        live_bqa = 0.0
                else:
                    fq = min(live_bq, si)
            if fq > 0:
                cash -= live_bpx * fq * (1.0 + mf)
                inv += fq
                live_bq -= fq
                fills[nf, 0] = i
                fills[nf, 1] = 1
                fills[nf, 2] = live_bpx
                fills[nf, 3] = fq
                fills[nf, 4] = 1
                nf += 1
        if sd[i] > 0 and live_aq > 0:  # 買い手主導=売り指値に当たる
            fq = 0.0
            if pi > live_apx:
                fq = min(live_aq, si)
            elif pi == live_apx:
                if live_aqa > 0:
                    live_aqa -= si
                    if live_aqa < 0:
                        fq = min(live_aq, -live_aqa)
                        live_aqa = 0.0
                else:
                    fq = min(live_aq, si)
            if fq > 0:
                cash += live_apx * fq * (1.0 - mf)
                inv -= fq
                live_aq -= fq
                fills[nf, 0] = i
                fills[nf, 1] = -1
                fills[nf, 2] = live_apx
                fills[nf, 3] = fq
                fills[nf, 4] = 1
                nf += 1
        # 4) 成行(縮め)の約定: 遅延後の最初の同じ向きの約定の価格
        if tk_side != 0 and ti >= tk_eff and sd[i] == tk_side:
            q = min(tk_qty, abs(inv))
            if (tk_side < 0 and inv > 0) or (tk_side > 0 and inv < 0):
                if tk_side < 0:
                    cash += pi * q * (1.0 - tf)
                    inv -= q
                else:
                    cash -= pi * q * (1.0 + tf)
                    inv += q
                fills[nf, 0] = i
                fills[nf, 1] = tk_side
                fills[nf, 2] = pi
                fills[nf, 3] = q
                fills[nf, 4] = 0
                nf += 1
                n_tk += 1
            tk_side = 0
        cash_a[i] = cash
        inv_a[i] = inv
    return cash_a, inv_a, fills[:nf], n_re, n_ca, n_tk


# {
#   "責務": {"run_mm": "約定の列と設定から、板貼りを再現して結果を返す"},
#   "引数": {
#     "t_s": "約定の時刻(UTC秒、小数可、昇順)", "price/size/side": "価格・数量・向き(+1=買い手主導=BUY、-1=SELL)",
#     "lot_q": "行ごとの1個の数量(基準単位。日ごとに lot_jpy/価格 を刻みに丸めたもの)", "tox_z": "bn_toxicityの結果(Noneなら毒性なし)",
#     "tox_t0": "tox_z[0]のUTC秒", "tick": "価格の刻み", "params": "MMParams"
#   },
#   "戻り値": "MMResult",
#   "エラー": {"ValueError": "入力の長さが違う・空の時"}
# }
def run_mm(t_s, price, size, side, lot_q, tox_z, tox_t0, tick, params: MMParams) -> MMResult:
    t = np.ascontiguousarray(t_s, dtype=np.float64)
    px = np.ascontiguousarray(price, dtype=np.float64)
    sz = np.ascontiguousarray(size, dtype=np.float64)
    sd = np.ascontiguousarray(side, dtype=np.int64)
    if not (len(t) == len(px) == len(sz) == len(sd) == len(lot_q)) or len(t) < 2:
        raise ValueError("入力の長さが違うか、約定が少なすぎます")
    lb, ls = last_prices(px, sd)
    z = np.zeros(1) if tox_z is None else np.ascontiguousarray(tox_z, dtype=np.float64)
    cash, inv, fills, n_re, n_ca, n_tk = _run(
        t,
        px,
        sz,
        sd,
        lb,
        ls,
        np.ascontiguousarray(lot_q, dtype=np.float64),
        z,
        int(tox_t0),
        params.to_array(),
        float(tick),
    )
    ref = np.where((lb > 0) & (ls > 0), 0.5 * (lb + ls), np.where(lb > 0, lb, ls))
    return MMResult(
        cash, inv, ref, fills, {"requote": int(n_re), "cancel": int(n_ca), "taker": int(n_tk)}
    )


# {
#   "責務": {"last_prices": "行ごとに、直近の買い手主導の価格と売り手主導の価格(まだ無ければ0)を返す"},
#   "引数": {"px": "価格", "sd": "向き"},
#   "戻り値": "(買い手主導の最後の価格, 売り手主導の最後の価格)"
# }
def last_prices(px, sd):
    n = len(px)
    idx = np.arange(n)
    ib = np.maximum.accumulate(np.where(sd > 0, idx, -1))
    isl = np.maximum.accumulate(np.where(sd < 0, idx, -1))
    lb = np.where(ib >= 0, px[np.maximum(ib, 0)], 0.0)
    ls = np.where(isl >= 0, px[np.maximum(isl, 0)], 0.0)
    return lb, ls


# {
#   "責務": {"daily_result": "再現の結果を、取引日(日本時間7:00境)ごとの損益に直す"},
#   "引数": {"res": "MMResult", "ts_ms": "行ごとの約定の時刻(UTCミリ秒)", "capital_jpy": "bpに直す元手(円)"},
#   "戻り値": "dict(days: 取引日の番号, pnl_jpy: 日の損益(円), pnl_bp: 元手に対するbp, fills: 日の約定数, inv_end: 日末の相対在庫)",
#   "補足": "損益=日末の(現金+相対在庫×基準価格)の前日末との差。約定が無い日は稼働の印が偽になる(fills=0)"
# }
def daily_result(res: MMResult, ts_ms, capital_jpy: float) -> dict:
    day = (np.asarray(ts_ms, dtype=np.int64) + _DAY_SHIFT_MS) // _DAY_MS
    ud, first = np.unique(day, return_index=True)
    last = np.concatenate([first[1:] - 1, [len(day) - 1]])
    eq = res.cash[last] + res.inv[last] * res.ref[last]
    pnl = np.diff(np.concatenate([[0.0], eq]))
    nf = np.zeros(len(ud))
    if len(res.fills):
        fd = np.searchsorted(ud, day[res.fills[:, 0].astype(int)])
        nf = np.bincount(fd, minlength=len(ud)).astype(float)
    return {
        "days": ud,
        "pnl_jpy": pnl,
        "pnl_bp": pnl / capital_jpy * 1e4,
        "fills": nf,
        "inv_end": res.inv[last],
    }


# {
#   "責務": {"markouts": "メイカーの約定ごとの、約定のh秒後の基準価格との差(bp、有利が正)。逆選択の大きさを測る"},
#   "引数": {"res": "MMResult", "t_s": "行ごとの時刻(秒)", "horizons": "秒の一覧"},
#   "戻り値": "{h: 約定ごとのbpの配列}"
# }
def markouts(res: MMResult, t_s, horizons=(1, 10, 60)) -> dict:
    f = res.fills[res.fills[:, 4] == 1] if len(res.fills) else res.fills
    out = {}
    for h in horizons:
        if not len(f):
            out[h] = np.array([])
            continue
        i = f[:, 0].astype(int)
        j = np.minimum(np.searchsorted(t_s, t_s[i] + h), len(t_s) - 1)
        out[h] = f[:, 1] * (res.ref[j] - f[:, 2]) / f[:, 2] * 1e4
    return out
