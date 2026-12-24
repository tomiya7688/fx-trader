"""積立てて売る方式の部品(accumulate_sell)のテスト。

確かめること:
- 後の行を変えても、それより前の約定と口座の値は変わらない(未来を使わない)
- 現金は負にならず、投入した額(積立て＋売った代金)を超えて買わない
- 最小数量に届かない買付は建てず、件数を数えて、残りの現金を次の回へ繰り越す
- 利益の目標に達した日の翌日の寄りで全部売る。損切りは平均から−30%で翌日の寄りに売る
- 含み損は期末の時価評価に入る。日の損益の合計は、期末の口座の値から投入を引いた額と一致する
"""

from __future__ import annotations

import datetime as dt

import numpy as np

from fx_trader.predict.accumulate_sell import (
    contribution_days,
    max_drawdown_jpy,
    simulate_symbol,
)

# 2024-01-01 は月曜日。日の番号は 1970-01-01 からの日数
DAY0 = (dt.date(2024, 1, 1) - dt.date(1970, 1, 1)).days


def _series(closes, opens=None):
    n = len(closes)
    days = np.arange(DAY0, DAY0 + n, dtype=np.int64)
    c = np.asarray(closes, dtype=float)
    o = c.copy() if opens is None else np.asarray(opens, dtype=float)
    return days, o, c


# {
#   "責務": {"test_contribution_days": "週と月の最初の取引日の位置が正しく出ることを確かめる"},
#   "処理": ["2024年1月の毎日を並べ、週・月の先頭の位置を期待値と比べる"],
#   "引数": {},
#   "戻り値": {}
# }
def test_contribution_days_weekly_and_monthly():
    days = np.arange(DAY0, DAY0 + 70, dtype=np.int64)  # 2024-01-01 から 10週強
    weekly = contribution_days(days, "weekly")
    monthly = contribution_days(days, "monthly")
    assert list(weekly[:3]) == [0, 7, 14]
    # 2024-02-01 は 2024-01-01 から31日後、2024-03-01 は 60日後
    assert list(monthly) == [0, 31, 60]


# {
#   "責務": {"test_future_rows_do_not_change_past_fills":
#     "後の行を書き換えても、それより前の約定と値が変わらないことを確かめる"},
#   "処理": [
#     "乱数の値で300日の系列を作り、250日目より後だけ書き換えて同じ方式を走らせ、
#     250日目までの約定と値を比べる"],
#   "引数": {},
#   "戻り値": {}
# }
def test_future_rows_do_not_change_past_fills():
    rng = np.random.default_rng(1)
    base = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.03, 300)))
    days, opens, closes = _series(base)
    k = 250
    alt_c = closes.copy()
    alt_o = opens.copy()
    alt_c[k + 1 :] = alt_c[k + 1 :] * 3.0
    alt_o[k + 1 :] = alt_o[k + 1 :] * 0.2
    idx = contribution_days(days, "weekly")
    amount = 10000.0 / len(idx)
    kw = dict(
        slot=10000.0,
        cost=0.001,
        unit=0.0001,
        contrib_idx=idx,
        amount=amount,
        target=0.05,
        stop=-0.3,
    )
    a = simulate_symbol(days, opens, closes, **kw)
    b = simulate_symbol(days, alt_o, alt_c, **kw)
    assert [f for f in a.fills if f[0] <= k] == [f for f in b.fills if f[0] <= k]
    assert np.allclose(a.value[: k + 1], b.value[: k + 1])


# {
#   "責務": {"test_cash_never_negative_and_no_overspend":
#     "現金が負にならず、買った額が積立ての額と売った代金の合計を超えないことを確かめる"},
#   "処理": ["上がって下がる系列で、利益目標と損切りの両方を有効にして走らせる",
#     "各日の現金と累計の額を確かめる"],
#   "引数": {},
#   "戻り値": {}
# }
def test_cash_never_negative_and_no_overspend():
    rng = np.random.default_rng(2)
    base = 50.0 * np.exp(np.cumsum(rng.normal(0.001, 0.05, 400)))
    days, opens, closes = _series(base)
    idx = contribution_days(days, "monthly")
    amount = 20000.0 / len(idx)
    run = simulate_symbol(
        days,
        opens,
        closes,
        slot=20000.0,
        cost=0.002,
        unit=0.01,
        contrib_idx=idx,
        amount=amount,
        target=0.10,
        stop=-0.30,
    )
    assert run.cash_min >= -1e-6
    assert run.spent_total <= run.invested + run.proceeds_total + 1e-6
    assert run.invested <= 20000.0 + 1e-6


# {
#   "責務": {"test_unaffordable_buy_is_counted_and_carried":
#     "最小数量に届かない買付は建てず件数に数え、
#     残りの現金を次の回へ繰り越すことを確かめる"},
#   "処理": ["1回あたりの額が最小数量の代金より小さい系列で走らせる",
#     "買えない回の件数と、後で初めて買えた回を確かめる"],
#   "引数": {},
#   "戻り値": {}
# }
def test_unaffordable_buy_is_counted_and_carried():
    days, opens, closes = _series([100.0] * 10)
    idx = np.arange(10, dtype=np.int64)
    run = simulate_symbol(
        days,
        opens,
        closes,
        slot=1000.0,
        cost=0.0,
        unit=1.0,
        contrib_idx=idx,
        amount=100.0,
        target=None,
        stop=None,
    )
    # 100円ずつ、1株100円。1回目は買え、2回目以降は1株の代金が現金に届く回に買う
    assert run.buys == 10
    assert run.buy_failed == 0
    run2 = simulate_symbol(
        days,
        opens,
        closes,
        slot=1000.0,
        cost=0.0,
        unit=2.0,
        contrib_idx=idx,
        amount=100.0,
        target=None,
        stop=None,
    )
    # 2株＝200円に届くのは2回目。1回目は買えず、繰り越す
    assert run2.buy_failed == 5
    assert run2.buys == 5
    assert run2.fills[0][0] == 1


# {
#   "責務": {"test_target_sells_next_open": "目標に達した日の翌日の寄りで全部売ることを確かめる"},
#   "処理": ["1日目に買い、上がり続ける系列で走らせる",
#     "売りの約定の日と価格を、目標に達した日の翌日の寄りと比べる"],
#   "引数": {},
#   "戻り値": {}
# }
def test_target_sells_next_open():
    closes = [100.0, 101.0, 102.0, 104.0, 106.0, 108.0]
    opens = [100.0, 100.5, 101.5, 103.0, 105.0, 107.0]
    days, o, c = _series(closes, opens)
    run = simulate_symbol(
        days,
        o,
        c,
        slot=1000.0,
        cost=0.0,
        unit=1.0,
        contrib_idx=np.array([0], dtype=np.int64),
        amount=1000.0,
        target=0.05,
        stop=None,
    )
    sells = [f for f in run.fills if f[1] == "sell"]
    assert len(sells) == 1
    # 買値100(費用0)。引けの利益は4日目(引け106)で初めて6%となり5%を超える。
    # 翌日(5日目)の寄り107で売る
    assert sells[0][0] == 4 + 1
    assert sells[0][3] == o[5]


# {
#   "責務": {"test_stop_loss_sells_next_open":
#     "平均から−30%に達した日の翌日の寄りで全部売ることを確かめる"},
#   "処理": ["1日目に買い、下がる系列で走らせる", "損切りの約定の日を確かめる"],
#   "引数": {},
#   "戻り値": {}
# }
def test_stop_loss_sells_next_open():
    closes = [100.0, 90.0, 75.0, 68.0, 60.0]
    days, o, c = _series(closes)
    run = simulate_symbol(
        days,
        o,
        c,
        slot=1000.0,
        cost=0.0,
        unit=1.0,
        contrib_idx=np.array([0], dtype=np.int64),
        amount=1000.0,
        target=None,
        stop=-0.30,
    )
    sells = [f for f in run.fills if f[1] == "sell"]
    assert len(sells) == 1
    # 引け75で−25%、68で−32%。68の日の翌日（4日目）の寄りで売る
    assert sells[0][0] == 4


# {
#   "責務": {"test_unrealized_loss_in_final_value":
#     "含み損が期末の時価評価に入り、日の損益の合計と一致することを確かめる"},
#   "処理": ["下がる系列で積立てのみ走らせる", "期末の値と、日の損益の合計を比べる"],
#   "引数": {},
#   "戻り値": {}
# }
def test_unrealized_loss_in_final_value():
    closes = [100.0, 80.0, 60.0, 50.0]
    days, o, c = _series(closes)
    idx = np.array([0, 1], dtype=np.int64)
    run = simulate_symbol(
        days,
        o,
        c,
        slot=200.0,
        cost=0.01,
        unit=1.0,
        contrib_idx=idx,
        amount=100.0,
        target=None,
        stop=None,
    )
    assert run.final_value < run.invested
    assert np.isclose(run.pnl.sum(), run.final_value - run.invested)


# {
#   "責務": {"test_drawdown_jpy":
#     "最大の下落（円）が、累計の損益の山からの最大の下げとして出ることを確かめる"},
#   "処理": ["既知の損益の列で最大の下落を計算し、期待値と比べる"],
#   "引数": {},
#   "戻り値": {}
# }
def test_drawdown_jpy():
    pnl = np.array([100.0, -50.0, -120.0, 300.0, -10.0])
    # 累計(始点0を含む): 0, 100, 50, -70, 230, 220。-70の時点の山は100なので下落は-170
    assert np.isclose(max_drawdown_jpy(pnl), -170.0)


# {
#   "責務": {"test_sell_day_contribution_is_deposited_not_bought":
#     "売った日が積立ての日と重なる時、買わずに入金だけし、次の回で全額を買うことを確かめる"},
#   "処理": [
#     "日足の終値が目標に達した翌日（月曜）が積立ての日になる系列を作る",
#     "月曜は売りだけで買わないこと、現金が売却代金＋入金になること、次の回で買うことを確かめる"],
#   "引数": {},
#   "戻り値": {}
# }
def test_sell_day_contribution_is_deposited_not_bought():
    # 0日目(月)に10株買い、6日目(日)の引けで目標5%に達する。7日目(月)は積立ての日
    closes = [100.0] * 6 + [110.0] * 9
    opens = [100.0] * 7 + [110.0] * 8
    days, o, c = _series(closes, opens)
    run = simulate_symbol(
        days,
        o,
        c,
        slot=3000.0,
        cost=0.0,
        unit=1.0,
        contrib_idx=np.array([0, 7, 14], dtype=np.int64),
        amount=1000.0,
        target=0.05,
        stop=None,
    )
    assert [(f[0], f[1]) for f in run.fills] == [(0, "buy"), (7, "sell"), (14, "buy")]
    sell = run.fills[1]
    assert sell[2] == 10 and sell[3] == 110.0 and sell[4] == 1100.0
    # 7日目は入金1000円だけ現金に入り、買わない。買えない回の件数には数えない
    assert run.sell_day_skips == 1
    assert run.buy_failed == 0
    # 14日目の現金は、売却代金1100＋7日目の入金1000＋14日目の入金1000＝3100
    # 110円の株を28株買い、20円が残る
    assert run.fills[2][2] == 28
    assert np.isclose(run.fills[2][4], 3100.0 - 28 * 110.0)
    assert run.cash_min >= -1e-6


# {
#   "責務": {"test_convert_to_jpy_uses_previous_day_fx_for_open":
#     "寄値は前日までの為替、終値は当日の為替で円に直すことを確かめる"},
#   "処理": ["為替が日ごとに変わる系列で換算し、寄値と終値の換算に使った値を比べる",
#     "前日の為替が無い先頭日は落ちることを確かめる"],
#   "引数": {},
#   "戻り値": {}
# }
def test_convert_to_jpy_uses_previous_day_fx_for_open():
    from fx_trader.predict.accumulate_sell import convert_to_jpy

    days = np.array([DAY0, DAY0 + 1, DAY0 + 2], dtype=np.int64)
    opens = np.array([1.0, 1.0, 1.0])
    closes = np.array([1.0, 1.0, 1.0])
    fx_days = np.array([DAY0, DAY0 + 1, DAY0 + 2], dtype=np.int64)
    fx_vals = np.array([100.0, 200.0, 300.0])
    d, o, c = convert_to_jpy(days, opens, closes, fx_days, fx_vals)
    # 先頭日は前日の為替が無いので落ちる。1日目は寄値=0日目の為替100、終値=1日目の為替200
    assert list(d) == [DAY0 + 1, DAY0 + 2]
    assert list(o) == [100.0, 200.0]
    assert list(c) == [200.0, 300.0]


# {
#   "責務": {"test_convert_to_jpy_empty_when_no_fx":
#     "為替が無い時は空の系列を返し、どの日も円換算の値を作らないことを確かめる"},
#   "処理": ["為替の系列を空にして換算し、結果が空であることを確かめる"],
#   "引数": {},
#   "戻り値": {}
# }
def test_convert_to_jpy_empty_when_no_fx():
    from fx_trader.predict.accumulate_sell import convert_to_jpy

    days = np.array([DAY0, DAY0 + 1], dtype=np.int64)
    empty = np.array([], dtype=np.int64)
    d, o, c = convert_to_jpy(days, np.ones(2), np.ones(2), empty, np.array([]))
    assert len(d) == 0 and len(o) == 0 and len(c) == 0


# {
#   "責務": {"test_variant_label_from_config_values":
#     "版の名前が設定の値（目標・損切り）から作られ、従来の名前と一致することを確かめる"},
#   "処理": ["頻度・目標・損切りから名前を作り、従来の名前と比べる"],
#   "引数": {},
#   "戻り値": {}
# }
def test_variant_label_from_config_values():
    from fx_trader.predict.accumulate_sell import variant_label

    assert variant_label("weekly", 0.05, None) == "積立て・weekly・目標5%・損切りなし"
    assert variant_label("monthly", 0.10, -0.30) == "積立て・monthly・目標10%・損切り-30%"
    assert variant_label("weekly", 0.50, -0.30) == "積立て・weekly・目標50%・損切り-30%"


# {
#   "責務": {"test_day_index_with_shift": "時刻を、設定の時差で日の番号にできることを確かめる"},
#   "処理": ["UTC22時（日本時間7時）の境で、2時間の時差なら日が変わることを確かめる"],
#   "引数": {},
#   "戻り値": {}
# }
def test_day_index_with_shift():
    from fx_trader.predict.accumulate_sell import day_index_with_shift

    day_ms = 86_400_000
    t = (DAY0 + 1) * day_ms - 2 * 3_600_000  # UTC 22:00 ちょうど（日本時間7時）
    # 時差2時間なら、この時刻から新しい日（DAY0+1）。時差0なら、まだ前の日（DAY0）
    assert day_index_with_shift(t, 2 * 3_600_000) == DAY0 + 1
    assert day_index_with_shift(t, 0) == DAY0
