"""核と衛星（core-satellite）の方式を、1銘柄の日足で模擬する部品。

利用者の案: 「持っておく分」と「売る分」を別々に考え、最初の日にまとめて買う。
- 初日に元手を一括で買い、その一部を「持つ分」（期末まで売らない）にする。残りが「売る分」。
- 売る分は、直近の買値から +T%（往復の費用の後）に達した日の翌日の寄りで売る。
- 売った現金は、売値から D% 下がった日の翌日の寄りで買い戻す（現金が全部入る）。

確かめること（tests/test_core_satellite.py）:
- 判断は日tの引けまでの値だけで行い、約定は翌日の寄り。後の行を変えても前の約定は変わらない
- 現金は負にならず、投入の額（一括）を超えて買わない
- 最小数量の整数倍だけ買う。届かない買付は建てず件数に数え、現金は残す
- 持つ分は期末まで売らない。売る分は目標の翌日の寄りで売り、買い戻しは売値からの下落の翌日の寄り

設計: docs/features/core-satellite.md。
読み込みと合否は scripts/research/core_satellite_run.py が行う。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


# {
#   "責務": {"CoreRun": "1銘柄の核と衛星の模擬の結果（日ごとの口座の値と損益、約定、件数）を持つ"},
#   "フィールド": {
#     "value": "日ごとの口座の値（現金＋保有の時価−片道費用）",
#     "pnl": "日ごとの損益（値の増え−その日の入金）",
#     "invested": "投入の額（一括の元手）",
#     "final_value": "期末の口座の値（引けで時価評価、片道費用の後）",
#     "realized": "売る分で実現した損益（売却代金−売った分の買付額）",
#     "cash_min": "現金の最小値（0以上であること）",
#     "buys": "建てた回数（初日の買付と買い戻しの合計）",
#     "sells": "売る分を全部売った回数",
#     "buy_failed": "最小数量に届かず買えなかった回数",
#     "hold_failed": "持つ分が最小数量に届かず買えなかった日の数（初日のみ、0か1）",
#     "hold_units": "持つ分の数量（期末まで変わらない）",
#     "fills": "約定の一覧 (位置, 種類 buy_hold/buy_trade/sell/rebuy, 数量, 価格, 約定後の現金)"
#   }
# }
@dataclass
class CoreRun:
    value: np.ndarray
    pnl: np.ndarray
    invested: float
    final_value: float
    realized: float
    cash_min: float
    buys: int
    sells: int
    buy_failed: int
    hold_failed: int
    hold_units: float
    fills: list[tuple] = field(default_factory=list)


# {
#   "責務": {"simulate_core_satellite":
#     "1銘柄を、初日の一括買いと売る分の規則で日足に沿って模擬し、"
#     "日ごとの口座の値と損益を返す"},
#   "処理": [
#     "初日: 元手を入金し、持つ分（割合×元手÷買付単価の整数倍）を買う",
#     "持つ分が届かなければ件数に数え、元手は売る分へ回す。残りで売る分を買う",
#     "各日: 前日の引けで決まった売りを寄りで全部売り、売値を基準価格にする",
#     "各日: 前日の引けで決まった買い戻しを寄りで行う。現金の全部を買う",
#     "買い戻しは最小数量の整数倍。届かなければ件数に数えて以後は買わない",
#     "引けで口座の値（現金＋保有×引け×(1−費用)）と日の損益を記録する",
#     "売る分を持っていれば、平均取得価格に対する引けの純損益が目標に達したら",
#     "翌日の売りを決める",
#     "売る分を持っていない時、基準価格から D% 下がった引けなら翌日の買い戻しを決める"
#   ],
#   "引数": {
#     "days": "日の番号（昇順）", "opens": "寄値（円）", "closes": "終値（円）",
#     "slot": "元手（円、初日に一括で入金する額）", "cost": "片道の費用（割合）",
#     "unit": "最小数量（スカラーか日ごとの配列。買付の刻みにだけ使う）",
#     "hold_frac": "持つ分の割合（0以上1以下。1.0 は一括で持つだけ）",
#     "target": "売る分の利益の目標（割合、無しは売らない）",
#     "dip": "買い戻しの下落幅（割合、無しは売らない。target と両方を指定するか両方無しにする）"
#   },
#   "戻り値": {"run": "CoreRun"},
#   "エラー": ["配列の長さが揃わない、持つ分の割合が0〜1でない、"
#     "target と dip の片方だけの時は ValueError"]
# }
def simulate_core_satellite(
    days: np.ndarray,
    opens: np.ndarray,
    closes: np.ndarray,
    *,
    slot: float,
    cost: float,
    unit: float | np.ndarray,
    hold_frac: float,
    target: float | None = None,
    dip: float | None = None,
) -> CoreRun:
    n = len(days)
    if not (len(opens) == n and len(closes) == n):
        raise ValueError("日・寄値・終値の長さが揃っていません")
    if not (0.0 <= hold_frac <= 1.0):
        raise ValueError("持つ分の割合は0以上1以下にしてください")
    if (target is None) != (dip is None):
        raise ValueError(
            "利益の目標と買い戻しの下落幅は両方を指定するか、両方とも無しにしてください"
        )
    # 日ごとの最小数量。買付の刻みにだけ使う（分割の前は比の分だけ多い）
    units = np.broadcast_to(np.asarray(unit, dtype=float), (n,))
    if not np.all(np.isfinite(units)) or np.any(units <= 0):
        raise ValueError("最小数量は正の有限な値にしてください")
    value = np.zeros(n)
    pnl = np.zeros(n)
    fills: list[tuple] = []
    # 現金・持つ分の数量・売る分の数量と買付額（費用込み、平均取得価格の計算に使う）
    cash = 0.0
    q_hold = 0.0
    q_trade = 0.0
    spent_trade = 0.0
    realized = 0.0
    cash_min = 0.0
    buys = sells = buy_failed = hold_failed = 0
    # 前日の引けで決まった売り・買い戻し（翌日の寄りで約定）
    pending_sell = False
    pending_rebuy = False
    # 売った時の寄値（基準価格）。買い戻しの下落の基準。
    # 買い戻しに失敗したら None にして以後は買わない
    ref_price: float | None = None
    prev_value = 0.0
    for i in range(n):
        u = float(units[i])
        if i == 0 and n > 0:
            # 初日: 元手を入金し、持つ分を買い、残りで売る分を買う
            cash += slot
            price = opens[0] * (1.0 + cost)
            if hold_frac > 0.0:
                m = int(math.floor(hold_frac * slot / (price * u) + 1e-12))
                if m >= 1:
                    spend = m * u * price
                    cash -= spend
                    q_hold += m * u
                    buys += 1
                    fills.append((0, "buy_hold", m * u, float(opens[0]), cash))
                else:
                    hold_failed += 1
            if hold_frac < 1.0:
                m = int(math.floor(cash / (price * u) + 1e-12))
                if m >= 1:
                    spend = m * u * price
                    cash -= spend
                    q_trade += m * u
                    spent_trade = spend
                    buys += 1
                    fills.append((0, "buy_trade", m * u, float(opens[0]), cash))
                else:
                    buy_failed += 1
        # 前日の引けで決まった売りを、寄りで全部売る（売る分だけ）。売値を基準価格にする
        if pending_sell and q_trade > 0:
            proceeds = q_trade * opens[i] * (1.0 - cost)
            cash += proceeds
            realized += proceeds - spent_trade
            fills.append((i, "sell", q_trade, float(opens[i]), cash))
            q_trade = 0.0
            spent_trade = 0.0
            sells += 1
            ref_price = float(opens[i])
        pending_sell = False
        # 前日の引けで決まった買い戻しを、寄りで現金の全部を買う（最小数量の整数倍）
        if pending_rebuy:
            pending_rebuy = False
            price = opens[i] * (1.0 + cost)
            m = int(math.floor(cash / (price * u) + 1e-12))
            if m >= 1:
                spend = m * u * price
                cash -= spend
                q_trade += m * u
                spent_trade = spend
                buys += 1
                fills.append((i, "rebuy", m * u, float(opens[i]), cash))
            else:
                # 買えない時は以後の買い戻しを止め、現金を残す（件数に数える）
                buy_failed += 1
                ref_price = None
        cash_min = min(cash_min, cash)
        # 引けの口座の値と、その日の損益（値の増え−入金。入金は初日の元手だけ）
        value[i] = cash + (q_hold + q_trade) * closes[i] * (1.0 - cost)
        contrib = slot if i == 0 else 0.0
        pnl[i] = value[i] - prev_value - contrib
        prev_value = value[i]
        # 判断（引けの値だけを使い、約定は翌日の寄り）
        if target is not None:
            if q_trade > 0:
                avg = spent_trade / q_trade
                net = closes[i] * (1.0 - cost) / avg - 1.0
                if net >= target:
                    pending_sell = True
            elif ref_price is not None and cash > 0 and closes[i] <= ref_price * (1.0 - dip):
                pending_rebuy = True
    final_value = float(value[-1]) if n else 0.0
    return CoreRun(
        value=value,
        pnl=pnl,
        invested=float(slot) if n else 0.0,
        final_value=final_value,
        realized=float(realized),
        cash_min=float(cash_min),
        buys=buys,
        sells=sells,
        buy_failed=buy_failed,
        hold_failed=hold_failed,
        hold_units=float(q_hold),
        fills=fills,
    )
