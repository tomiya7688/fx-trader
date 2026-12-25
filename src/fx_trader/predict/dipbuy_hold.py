"""安い時に買って、上がったら売る（長く持ってよい）方式を、1銘柄の日足で模擬する部品。

確かめること（tests/test_dipbuy_hold.py）:
- 買いの条件は、判断する日より前の値だけで決まる。売りは判断の翌日の寄りで約定する
- 同じ銘柄の次の買いは、前の買いの日から min_gap_days 日以上あと
- 現金は負にならず、買付は最小数量の整数倍。届かない回は「買えなかった回」に数える（1倍、借りない）
- 窓の開始より前には建てない。日の境は呼び出し側の時差（UTC22時＝日本時間7時）で決める

設計: docs/features/accumulate-sell.md の「押し目買いの版」。事前登録: config/dipbuy_hold.toml。
読み込みと合否は scripts/research/dipbuy_hold_run.py が行う。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

_DAY_MS = 86_400_000


# {
#   "責務": {"dip_signal":
#     "各日について、直近N日の高値の最大から D 以上下がった前日の引けかを判定する"},
#   "処理": [
#     "日tの判定は、日t−N から日t−1 までの高値の最大と、日t−1の終値だけで決める",
#     "日tの値は使わない",
#     "窓が連続するN日でない（日の番号に欠けがある）時、履歴がN日に満たない時は買わない",
#     "終値 ≦ 最大高値 × (1 − D) の日を条件成立（誤差は 1e-12 まで許す）"
#   ],
#   "引数": {
#     "days": "日の番号（昇順）",
#     "highs": "日ごとの高値（円）",
#     "closes": "日ごとの終値（円）",
#     "lookback": "直近の日数 N（窓は日t−N から t−1）",
#     "drop": "下落の幅 D（割合。0.3 は30%下）"
#   },
#   "戻り値": {"signal": "日ごとの条件成立（bool、長さは days と同じ。成立した日の寄りで買う）"},
#   "エラー": ["lookback が 1 未満、または配列の長さが揃わない時は ValueError"]
# }
def dip_signal(
    days: np.ndarray,
    highs: np.ndarray,
    closes: np.ndarray,
    lookback: int,
    drop: float,
) -> np.ndarray:
    n = len(days)
    if lookback < 1:
        raise ValueError("lookback は1以上にしてください")
    if not (len(highs) == n and len(closes) == n):
        raise ValueError("日・高値・終値の長さが揃っていません")
    out = np.zeros(n, dtype=bool)
    days = np.asarray(days, dtype=np.int64)
    for i in range(lookback, n):
        # 窓（日t−N から t−1）の日が連続しているかを確かめる（欠けた日があれば判断しない）
        if days[i - 1] - days[i - lookback] != lookback - 1:
            continue
        peak = float(np.max(highs[i - lookback : i]))
        # 日t−1の引けが、窓の高値の最大から D 以上下か（境界は含む。誤差は1e-12まで許す）
        out[i] = float(closes[i - 1]) <= peak * (1.0 - drop) + 1e-12
    return out


# {
#   "責務": {"DipRun": "1銘柄の押し目買いの模擬の結果（日ごとの口座の値と損益、約定、件数）を持つ"},
#   "フィールド": {
#     "value": "日ごとの口座の値（現金＋保有の時価×(1−費用)）。窓の外は0",
#     "pnl": "日ごとの損益（値の増え−窓の開始日の入金）。合計は net と一致する",
#     "final_value": "窓の最後の日の口座の値（引けで時価評価）",
#     "net": "費用の後の円（final_value − 入金の枠）",
#     "realized": "売った分の実現した円（売却代金−売った分の買付額）",
#     "buys": "建てた回数",
#     "buy_failed": "条件は成立したが最小数量に届かず買えなかった回数",
#     "sells": "全部売った回数",
#     "gap_skips": "条件は成立したが、前の買いから間隔が足りず買わなかった回数",
#     "held_ratio": "窓の日ごとの、保有の時価÷枠 の平均（資金を入れていた割合）",
#     "held_days_share": "窓の日のうち保有がある日の割合",
#     "fills": "約定の一覧 (位置, 種類 buy/sell, 数量, 価格, 売買後の現金)"
#   }
# }
@dataclass
class DipRun:
    value: np.ndarray
    pnl: np.ndarray
    final_value: float
    net: float
    realized: float
    buys: int
    buy_failed: int
    sells: int
    gap_skips: int
    held_ratio: float
    held_days_share: float
    fills: list[tuple] = field(default_factory=list)


# {
#   "責務": {"simulate_dipbuy":
#     "1銘柄を、条件で買い、利益の目標で全部売る規則で、窓の中だけ日足に沿って模擬する"},
#   "処理": [
#     "窓の開始日に枠の全額を現金として入れる",
#     "各日の順に、(1)前日の引けで決まった売りを寄りで全部売る",
#     "(2)条件が成立し、前の買いから min_gap_days 日以上あれば、寄りで買う",
#     "買う額は「枠×buy_fraction」と現金の小さい方",
#     "最小数量の整数倍に切り下げ、届かなければ買えなかった回",
#     "(3)引けで口座の値と日の損益を記録する",
#     "(4)保有があり、平均取得価格に対する引けの純損益（費用込み）が目標以上なら翌日の売りを決める",
#     "窓の外の日には何もしない"
#   ],
#   "引数": {
#     "days": "日の番号（昇順）", "opens": "寄値（円）", "closes": "終値（円）",
#     "signal": "dip_signal の結果（日ごとの条件成立）", "slot": "1銘柄の枠（円）",
#     "cost": "片道の費用（割合）", "unit": "最小数量（正の数）",
#     "target": "利益の目標（割合。None は売らない）",
#     "buy_fraction": "1回の買付の枠に対する割合（例 0.1）",
#     "min_gap_days": "同じ銘柄の次の買いまでの最小の日数（日の番号の差）",
#     "start": "窓の開始位置（配列の添字）",
#     "end": "窓の終わりの次の位置（None なら配列の最後まで）"
#   },
#   "戻り値": {"run": "DipRun"},
#   "エラー": ["配列の長さが揃わない、または start・end が範囲外の時は ValueError"]
# }
def simulate_dipbuy(
    days: np.ndarray,
    opens: np.ndarray,
    closes: np.ndarray,
    signal: np.ndarray,
    *,
    slot: float,
    cost: float,
    unit: float,
    target: float | None,
    buy_fraction: float,
    min_gap_days: int,
    start: int = 0,
    end: int | None = None,
) -> DipRun:
    n = len(days)
    if not (len(opens) == n and len(closes) == n and len(signal) == n):
        raise ValueError("日・寄値・終値・条件の長さが揃っていません")
    stop = n if end is None else int(end)
    if not (0 <= start <= stop <= n):
        raise ValueError("窓の位置が範囲外です")
    if unit <= 0 or not np.isfinite(unit):
        raise ValueError("最小数量は正の有限な値にしてください")
    value = np.zeros(n)
    pnl = np.zeros(n)
    fills: list[tuple] = []
    cash = float(slot)  # 窓の開始日に枠の全額を入れる
    q = 0.0  # 保有の数量
    spent = 0.0  # 保有分の買付額（費用込み）。平均取得価格の分子
    realized = 0.0
    buys = buy_failed = sells = gap_skips = 0
    last_buy_day: int | None = None
    pending_sell = False
    prev_value = 0.0
    held_sum = 0.0
    held_days = 0
    for i in range(start, stop):
        # (1) 前日の引けで決まった売りを、寄りで全部売る
        if pending_sell and q > 0:
            proceeds = q * opens[i] * (1.0 - cost)
            cash += proceeds
            realized += proceeds - spent
            fills.append((i, "sell", q, float(opens[i]), cash))
            q = 0.0
            spent = 0.0
            sells += 1
        pending_sell = False
        # (2) 条件が成立した日は寄りで買う（同じ銘柄の次の買いは min_gap_days 日以上あと）
        if signal[i] and cash > 0:
            if last_buy_day is not None and int(days[i]) - last_buy_day < min_gap_days:
                gap_skips += 1
            else:
                price = opens[i] * (1.0 + cost)
                amount = min(slot * buy_fraction, cash)
                m = int(np.floor(amount / (price * unit) + 1e-12))
                if m >= 1:
                    qty = m * unit
                    spend = qty * price
                    cash -= spend
                    q += qty
                    spent += spend
                    buys += 1
                    last_buy_day = int(days[i])
                    fills.append((i, "buy", qty, float(opens[i]), cash))
                else:
                    buy_failed += 1
        # (3) 引けの口座の値と、その日の損益（窓の開始日は入金を引く）
        value[i] = cash + q * closes[i] * (1.0 - cost)
        pnl[i] = value[i] - prev_value - (slot if i == start else 0.0)
        prev_value = value[i]
        held_sum += q * closes[i] / slot if slot > 0 else 0.0
        held_days += 1 if q > 0 else 0
        # (4) 保有があり、平均取得価格に対する引けの純損益（費用込み）が目標以上なら翌日の寄りで売る
        if q > 0 and target is not None:
            avg = spent / q
            net_ret = closes[i] * (1.0 - cost) / avg - 1.0
            if net_ret >= target:
                pending_sell = True
    width = stop - start
    final_value = float(value[stop - 1]) if width > 0 else float(slot)
    return DipRun(
        value=value,
        pnl=pnl,
        final_value=final_value,
        net=final_value - float(slot),
        realized=float(realized),
        buys=buys,
        buy_failed=buy_failed,
        sells=sells,
        gap_skips=gap_skips,
        held_ratio=float(held_sum / width) if width > 0 else 0.0,
        held_days_share=float(held_days / width) if width > 0 else 0.0,
        fills=fills,
    )


# {
#   "責務": {"daily_from_minutes":
#     "時刻順の1分足を、時差をずらした日の境で日足（寄・高・終）にまとめる"},
#   "処理": [
#     "(時刻＋時差) を1日の長さで割った商を日の番号にする",
#     "同じ日の連続した区間を取り、寄値は最初の値、高値は最大、終値は最後の値にする"
#   ],
#   "引数": {
#     "t_ms": "時刻（エポックのミリ秒、昇順）", "opens": "1分足の寄値", "highs": "1分足の高値",
#     "closes": "1分足の終値", "shift_ms": "日の境をずらす量（ミリ秒。UTC22時の境は +2時間）"
#   },
#   "戻り値": {"days": "日の番号", "opens": "日の寄値", "highs": "日の高値", "closes": "日の終値"},
#   "エラー": ["配列の長さが揃わない時は ValueError。空の入力は空の配列"]
# }
def daily_from_minutes(
    t_ms: np.ndarray,
    opens: np.ndarray,
    highs: np.ndarray,
    closes: np.ndarray,
    shift_ms: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    t = np.asarray(t_ms, dtype=np.int64)
    if not (len(opens) == len(highs) == len(closes) == len(t)):
        raise ValueError("時刻・寄値・高値・終値の長さが揃っていません")
    if len(t) == 0:
        empty = np.array([], dtype=np.int64)
        return empty, np.array([], float), np.array([], float), np.array([], float)
    day = (t + int(shift_ms)) // _DAY_MS
    # 同じ日の連続した区間の先頭と末尾
    head = np.flatnonzero(np.r_[True, day[1:] != day[:-1]])
    tail = np.r_[head[1:], len(day)] - 1
    o = np.asarray(opens, dtype=float)[head]
    h = np.maximum.reduceat(np.asarray(highs, dtype=float), head)
    c = np.asarray(closes, dtype=float)[tail]
    return day[head], o, h, c
