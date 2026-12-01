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


# {
#   "責務": {"test_standing_book_uses_only_received_quotes": "受け取った気配だけを使う"},
#   "引数": {},
#   "戻り値": []
# }
def test_standing_book_uses_only_received_quotes():
    recv = np.array([1_500, 3_000, 30_000])
    bid = np.array([99.0, 100.0, 101.0])
    ask = np.array([101.0, 102.0, 103.0])
    size = np.array([10.0, 0.001, 10.0])
    found = xlag.standing_book(
        recv, bid, size, ask, size, start_s=0, count=40, max_age_s=10, notional=500.0
    )
    # 2秒の始まりには1.5秒に受けた気配があります。1秒の始まりにはまだありません
    assert np.isnan(found.buy_first[1])
    assert found.buy_first[2] == 101.0
    assert found.sell_first[2] == 99.0
    # 3秒の気配は厚さが足りないので約定に使わず、中値の合図には使います
    assert np.isnan(found.buy_first[3])
    assert found.mid[3] == pytest.approx(101.0)
    # 10秒より古い気配は使いません
    assert np.isnan(found.buy_first[20])
    assert found.buy_first[31] == 103.0


# {
#   "責務": {"_noisy": "乱歩の先行側と、遅れて追う約定の列を作る"},
#   "引数": {"seed": "乱数の種"},
#   "戻り値": ["先行側の価格", "約定(時刻ミリ秒、価格、向き)"]
# }
def _noisy(seed: int):
    rng = np.random.default_rng(seed)
    lead = 10_000.0 * np.exp(np.cumsum(rng.normal(0, 4e-4, N)))
    t_ms = np.sort(rng.integers(0, N * 1000, 3 * N))
    side = rng.choice(np.array([1, -1], dtype=np.int8), t_ms.size)
    follow = lead[np.maximum(t_ms // 1000 - 3, 0)]
    return lead, (t_ms, follow * (1 + side * 1e-4), side)


# {
#   "責務": {"test_zero_latency_matches_one_second_delay": "遅れ0は、秒の格子の遅れ1と同じになる"},
#   "引数": {},
#   "戻り値": []
# }
def test_zero_latency_matches_one_second_delay():
    for seed in range(3):
        lead, trades = _noisy(seed)
        book = xlag.book(*trades, start_s=0, count=N)
        grid = xlag.run(lead, book, 60, 6.0, hold=30, delay=1, max_wait=2)
        fine = xlag.run_ms(lead, book, trades, 0, 60, 6.0, hold=30, latency_ms=0, max_wait=2)
        assert grid[0].size > 20
        np.testing.assert_array_equal(fine[0], grid[0])
        np.testing.assert_allclose(fine[1], grid[1])


# {
#   "責務": {"test_latency_takes_the_first_later_trade": "分かる時刻の後の約定で建てる"},
#   "引数": {},
#   "戻り値": []
# }
def test_latency_takes_the_first_later_trade():
    count = 200
    lead = np.full(count, 100.0)
    lead[100:] = 100.2  # 100秒目の中で上がるので、合図は101秒の始まりに分かります
    seconds = np.arange(count) * 1000
    t_ms = np.concatenate([seconds + 100, seconds + 600, seconds + 150])
    price = np.concatenate([np.full(count, 100.0), np.full(count, 100.1), np.full(count, 99.9)])
    side = np.concatenate([np.ones(2 * count), -np.ones(count)]).astype(np.int8)
    order = np.argsort(t_ms, kind="stable")
    trades = (t_ms[order], price[order], side[order])
    book = xlag.book(*trades, start_s=0, count=count)
    early = xlag.run_ms(lead, book, trades, 0, 60, 12.0, hold=10, latency_ms=0, max_wait=2)
    late = xlag.run_ms(lead, book, trades, 0, 60, 12.0, hold=10, latency_ms=300, max_wait=2)
    assert early[0].tolist() == [101] and late[0].tolist() == [101]
    # 遅れ0は101.100の買い、遅れ300ミリ秒は101.600の買いです。出は111秒の売りです
    assert early[1][0] == pytest.approx((99.9 / 100.0 - 1) * 1e4)
    assert late[1][0] == pytest.approx((99.9 / 100.1 - 1) * 1e4)


# {
#   "責務": {"test_relative_signals_follow_the_moves_not_the_levels": "水準の差でなく、直近の動きの差で合図を作る"},
#   "引数": {},
#   "戻り値": []
# }
def test_relative_signals_follow_the_moves_not_the_levels():
    lead = np.full(N, 1_000.0)
    follow = np.full(N, 50_000.0)  # 別の資産。水準が違っても合図にならない
    index, side = xlag.relative_signals(lead, follow, lookback=60, threshold=12.0)
    assert index.size == 0
    lead[3600:] *= 1.003  # 先行側が30bp上がり、追随側は動かない
    index, side = xlag.relative_signals(lead, follow, lookback=60, threshold=12.0)
    assert index.tolist() == [3600] and side.tolist() == [1.0]


# {
#   "責務": {"test_relative_signals_do_not_use_later_prices": "後の価格を変えても前の合図は同じ"},
#   "引数": {},
#   "戻り値": []
# }
def test_relative_signals_do_not_use_later_prices():
    rng = np.random.default_rng(1)
    lead = 100.0 * np.exp(np.cumsum(rng.normal(0, 3e-4, N)))
    follow = 100.0 * np.exp(np.cumsum(rng.normal(0, 3e-4, N)))
    base = xlag.relative_signals(lead, follow, 60, 8.0)
    changed = lead.copy()
    changed[5000:] *= 1.05
    other = xlag.relative_signals(changed, follow, 60, 8.0)
    kept = base[0] < 4990
    assert base[0][kept].tolist() == other[0][other[0] < 4990].tolist()
    assert base[0].size > 5
