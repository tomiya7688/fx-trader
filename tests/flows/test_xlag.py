"""取引所間の価格差を追う追試の部品を、合成した約定で確かめます。"""

import numpy as np
import pytest

from fx_trader.flows import xlag

N = 7200


# {
#   "責務": {"_world": "先行側が3600秒目に20bp上がり、追随側が指定の秒だけ遅れて追う約定を作る"},
#   "引数": {"lag": "追随の遅れ(秒)"},
#   "戻り値": ["先行側の円の価格", "追随側の約定(時刻ミリ秒、価格、向き)"]
# }
def _world(lag: int):
    lead = np.full(N, 10_000.0)
    lead[3600:] *= 1.002
    follow = np.full(N, 10_000.0)
    follow[3600 + lag :] *= 1.002
    seconds = np.repeat(np.arange(N), 2)
    side = np.tile(np.array([1, -1], dtype=np.int8), N)
    price = np.repeat(follow, 2) * (1 + side * 0.0001)  # 価格差は往復で2bp
    t_ms = seconds * 1000 + np.tile(np.array([100, 200]), N)
    return lead, (t_ms, price, side)


# {
#   "責務": {"test_book_places_first_trade_of_each_side": "秒ごとに、各向きの最初の約定を置く"},
#   "引数": {},
#   "戻り値": []
# }
def test_book_places_first_trade_of_each_side():
    t_ms = np.array([1100, 1200, 1300, 3500])
    price = np.array([101.0, 99.0, 102.0, 103.0])
    side = np.array([1, -1, 1, 1], dtype=np.int8)
    book = xlag.book(t_ms, price, side, start_s=0, count=5)
    assert book.buy_first[1] == 101.0
    assert book.sell_first[1] == 99.0
    assert np.isnan(book.buy_first[2])
    assert book.buy_first[3] == 103.0
    # 中値は、その秒の最後の買いと売りの平均を、先へ引き継ぎます
    assert book.mid[2] == pytest.approx((102.0 + 99.0) / 2)


# {
#   "責務": {"test_fast_entry_captures_the_catch_up": "早く入れば値幅を取り、遅ければ取れない"},
#   "引数": {},
#   "戻り値": []
# }
def test_fast_entry_captures_the_catch_up():
    lead, trades = _world(lag=4)
    book = xlag.book(*trades, start_s=0, count=N)
    early = xlag.run(lead, book, lookback=600, threshold=12.0, hold=300, delay=1, max_wait=10)
    late = xlag.run(lead, book, lookback=600, threshold=12.0, hold=300, delay=5, max_wait=10)
    assert early[0].tolist() == [3601]
    assert early[1][0] == pytest.approx(18.0, abs=0.2)
    assert late[1][0] == pytest.approx(-2.0, abs=0.2)


# {
#   "責務": {"test_signals_do_not_use_later_prices": "後の価格を変えても前の取引は同じ"},
#   "引数": {},
#   "戻り値": []
# }
def test_signals_do_not_use_later_prices():
    lead, trades = _world(lag=4)
    base = xlag.run(
        lead, xlag.book(*trades, start_s=0, count=N), 600, 12.0, hold=300, delay=1, max_wait=10
    )
    changed = lead.copy()
    changed[5000:] *= 0.99
    other = xlag.run(
        changed, xlag.book(*trades, start_s=0, count=N), 600, 12.0, hold=300, delay=1, max_wait=10
    )
    assert other[0][0] == base[0][0]
    assert other[1][0] == base[1][0]


# {
#   "責務": {"test_account_holds_one_position": "口座は、建玉がある間の合図を捨てる"},
#   "引数": {},
#   "戻り値": []
# }
def test_account_holds_one_position():
    entry = np.array([10, 20, 400])
    leave = np.array([310, 320, 700])
    value = np.array([1.0, 2.0, 3.0])
    kept = xlag.one_at_a_time(entry, leave)
    assert value[kept].tolist() == [1.0, 3.0]
