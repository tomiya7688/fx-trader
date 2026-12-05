# {
#   "責務": {"test_leadlag": "先行遅行の記録と模擬の部品を、合成の配信と価格で確かめる"}
# }
import asyncio
import json
import sqlite3
import time
from contextlib import asynccontextmanager

import numpy as np
import pytest

from fx_trader.leadlag import sim
from fx_trader.leadlag.feeds import (
    Fill,
    TickBucketer,
    Top,
    gmo_subscriptions,
    parse_binance_trade,
    parse_gmo,
)
from fx_trader.leadlag.recorder import run_recorder
from fx_trader.leadlag.store import LeadLagStore

_T0 = 1_796_000_000_000


# {
#   "責務": {"test_parse_binance_trade": "Binanceの約定の向きと包みの外し方を確かめる"},
#   "処理": ["まとめた配信の電文を読む", "mがTrueなら売り", "約定でない電文はNone"],
#   "引数": {},
#   "戻り値": []
# }
def test_parse_binance_trade() -> None:
    raw = json.dumps(
        {
            "stream": "btcusdt@trade",
            "data": {"e": "trade", "s": "BTCUSDT", "T": 5, "p": "100.5", "q": "2", "m": True},
        }
    )
    assert parse_binance_trade(raw) == ("BTCUSDT", 5, 100.5, 2.0, False)
    assert parse_binance_trade(json.dumps({"result": None, "id": 1})) is None


# {
#   "責務": {"test_parse_gmo": "GMOコインの板と約定と応答の読み方を確かめる"},
#   "処理": ["板は最良の値", "約定は1件", "片側が空の板と他の電文はNone"],
#   "引数": {},
#   "戻り値": []
# }
def test_parse_gmo() -> None:
    board = {
        "channel": "orderbooks",
        "symbol": "BTC_JPY",
        "timestamp": "2026-12-01T05:09:27.744Z",
        "asks": [{"price": "101", "size": "0.5"}, {"price": "102", "size": "1"}],
        "bids": [{"price": "99", "size": "0.2"}],
    }
    top = parse_gmo(json.dumps(board), 7)
    assert isinstance(top, Top)
    assert (top.bid, top.bid_size, top.ask, top.ask_size, top.recv_ms) == (99.0, 0.2, 101.0, 0.5, 7)
    assert top.exch_ms % 1000 == 744
    trade = {
        "channel": "trades",
        "symbol": "BTC_JPY",
        "timestamp": "2026-12-01T05:09:27.744Z",
        "price": "100",
        "size": "0.01",
        "side": "SELL",
    }
    fill = parse_gmo(json.dumps(trade), 8)
    assert isinstance(fill, Fill) and fill.side == "SELL"
    assert parse_gmo(json.dumps({**board, "bids": []}), 9) is None
    assert parse_gmo(json.dumps({"error": "x"}), 9) is None


# {
#   "責務": {"test_gmo_subscriptions": "購読の電文が銘柄ごとに板、約定の順になることを確かめる"},
#   "処理": ["2銘柄で4通になる"],
#   "引数": {},
#   "戻り値": []
# }
def test_gmo_subscriptions() -> None:
    messages = [json.loads(text) for text in gmo_subscriptions(["A", "B"])]
    assert [(m["symbol"], m["channel"]) for m in messages] == [
        ("A", "orderbooks"),
        ("A", "trades"),
        ("B", "orderbooks"),
        ("B", "trades"),
    ]
    # 約定は成立させた側だけを受ける。指定が無いと同じ約定が買いと売りの2回届く
    assert all(m.get("option") == "TAKER_ONLY" for m in messages if m["channel"] == "trades")
    assert all("option" not in m for m in messages if m["channel"] == "orderbooks")


# {
#   "責務": {"test_bucketer": "約定を区切りに束ね、区切りが変わると閉じることを確かめる"},
#   "処理": ["同じ区切りの2件を足す", "次の区切りで前を閉じる", "flushで残りを閉じる"],
#   "引数": {},
#   "戻り値": []
# }
def test_bucketer() -> None:
    bucketer = TickBucketer(100)
    assert bucketer.add("X", 1000, 990, 10.0, 1.0, True) is None
    assert bucketer.add("X", 1050, 1040, 11.0, 2.0, False) is None
    closed = bucketer.add("X", 1100, 1090, 12.0, 1.0, True)
    assert closed is not None
    assert (closed.price, closed.buy_qty, closed.sell_qty, closed.count, closed.recv_ms) == (
        11.0,
        1.0,
        2.0,
        2,
        1050,
    )
    assert bucketer.flush(1150) == []
    rest = bucketer.flush(1200)
    assert len(rest) == 1 and rest[0].price == 12.0
    with pytest.raises(ValueError):
        TickBucketer(0)


# {
#   "責務": {"test_store_skips_same_top": "同じ最良の気配を2回保存しないことを確かめる"},
#   "処理": ["同じ気配を2回、違う気配を1回書く", "2行だけ読める"],
#   "引数": {"tmp_path": "作業フォルダ"},
#   "戻り値": []
# }
def test_store_skips_same_top(tmp_path) -> None:
    with LeadLagStore(tmp_path / "ll.sqlite3") as store:
        top = Top("BTC_JPY", 1, 1, 99.0, 1.0, 101.0, 1.0)
        store.write([top, Top("BTC_JPY", 2, 2, 99.0, 1.0, 101.0, 1.0)])
        store.write([Top("BTC_JPY", 3, 3, 99.5, 1.0, 101.0, 1.0)])
        rows = store.read_tops("BTC_JPY", 0, 10)
        assert [row[0] for row in rows] == [1, 3]
        assert store.span() == (1, 3)
        assert store.latency_samples("tops") == [0, 0]
        with pytest.raises(ValueError):
            store.latency_samples("fills; DROP")


# {
#   "責務": {"_FakeSocket": "決めた電文を返し、送った電文を覚える接続"},
#   "フィールド": {"_messages": "返す電文", "sent": "送られた電文"},
#   "処理": ["電文を順に返し、尽きたら止まる"]
# }
class _FakeSocket:
    # {
    #   "責務": {"__init__": "返す電文を決める"},
    #   "処理": ["列を持つ"],
    #   "引数": {"messages": "返す電文"},
    #   "戻り値": []
    # }
    def __init__(self, messages: list[str]) -> None:
        self._messages = messages
        self.sent: list[str] = []

    # {
    #   "責務": {"send": "送った電文を覚える"},
    #   "処理": ["列に足す"],
    #   "引数": {"message": "電文"},
    #   "戻り値": []
    # }
    async def send(self, message: str) -> None:
        self.sent.append(message)

    # {
    #   "責務": {"__aiter__": "電文を順に返し、尽きたら長く待つ"},
    #   "処理": ["電文を返す", "尽きたら止める合図まで待つ"],
    #   "引数": {},
    #   "戻り値": {"messages": "電文の列"}
    # }
    async def __aiter__(self):
        for message in self._messages:
            yield message
        await asyncio.sleep(3600)


# {
#   "責務": {"test_recorder_writes_both_feeds": "2つの配信を受け取り、止めた時に全部を保存することを確かめる"},
#   "処理": ["偽の接続で2秒記録する", "区切りと気配と約定が保存される"],
#   "引数": {"tmp_path": "作業フォルダ"},
#   "戻り値": []
# }
def test_recorder_writes_both_feeds(tmp_path) -> None:
    binance = [
        json.dumps(
            {"data": {"e": "trade", "s": "BTCUSDT", "T": 1, "p": "100", "q": "1", "m": False}}
        ),
        json.dumps(
            {"data": {"e": "trade", "s": "BTCUSDT", "T": 2, "p": "101", "q": "1", "m": True}}
        ),
    ]
    gmo = [
        json.dumps(
            {
                "channel": "orderbooks",
                "symbol": "BTC_JPY",
                "timestamp": "2026-12-01T00:00:00.000Z",
                "asks": [{"price": "101", "size": "1"}],
                "bids": [{"price": "99", "size": "1"}],
            }
        ),
        json.dumps(
            {
                "channel": "trades",
                "symbol": "BTC_JPY",
                "timestamp": "2026-12-01T00:00:00.000Z",
                "price": "100",
                "size": "0.1",
                "side": "BUY",
            }
        ),
    ]

    @asynccontextmanager
    async def connect(url: str):
        yield _FakeSocket(binance if "binance" in url else gmo)

    clock = iter(range(_T0, _T0 + 10_000_000, 150))
    with LeadLagStore(tmp_path / "ll.sqlite3") as store:
        stats = asyncio.run(
            run_recorder(
                store,
                {"BTC_JPY": "BTCUSDT"},
                duration_s=1.5,
                connect=connect,
                now_ms=lambda: next(clock),
            )
        )
        assert stats.tops == 1 and stats.fills == 1
        assert len(store.read_ticks("BTCUSDT", 0, 2**62)) == 2
        assert len(store.read_tops("BTC_JPY", 0, 2**62)) == 1


# {
#   "責務": {"_synthetic": "先行する側の動きを、GMOコインがlag_ms遅れて追う合成の記録を作る"},
#   "処理": [
#     "先行する側は100ミリ秒ごとの乱歩に、ときどき大きな跳びを足す",
#     "GMOコインの中値は先行する側をlag_ms遅らせ、独立の乱歩(drift_bp)を足したもの。気配の差はspread_bp"
#   ],
#   "引数": {
#     "hours": "長さ(時間)", "lag_ms": "遅れ", "spread_bp": "気配の差(bp)", "seed": "乱数の種",
#     "drift_bp": "GMOコインだけの乱歩の1歩の大きさ(bp)。予想できない差になる"
#   },
#   "戻り値": {"rows": "(区切りの行, 気配の行)"}
# }
def _synthetic(hours: float, lag_ms: int, spread_bp: float, seed: int = 0, drift_bp: float = 0.0):
    rng = np.random.default_rng(seed)
    n = int(hours * 36_000)
    steps = rng.normal(0, 0.5e-4, n)
    jumps = rng.random(n) < 0.002
    steps[jumps] += rng.choice([-1, 1], jumps.sum()) * 15e-4
    log_px = np.log(10_000.0) + np.cumsum(steps)
    times = _T0 + np.arange(n) * 100
    ticks = [(int(t), int(t), float(np.exp(p))) for t, p in zip(times, log_px, strict=True)]
    shift = lag_ms // 100
    mid = np.r_[np.full(shift, log_px[0]), log_px[: n - shift]]
    mid = mid + np.cumsum(rng.normal(0, drift_bp / 1e4, n))
    half = spread_bp / 2e4
    tops = [
        (int(t), int(t), float(np.exp(m - half)), 1.0, float(np.exp(m + half)), 1.0)
        for t, m in zip(times, mid, strict=True)
    ]
    return ticks, tops


# {
#   "責務": {"test_simulate_finds_real_lag": "遅れがある合成の記録では、遅れより速く約定すれば費用後にプラスになることを確かめる"},
#   "処理": ["GMOが3秒遅れる記録を作る", "遅れ0.5秒で模擬する", "平均がプラス"],
#   "引数": {},
#   "戻り値": []
# }
def test_simulate_finds_real_lag() -> None:
    ticks, tops = _synthetic(4, lag_ms=3000, spread_bp=2.0)
    market = sim.build_market(ticks, tops)
    assert market is not None
    config = sim.SimConfig(1000, 4.0, 10, 500)
    trades = sim.simulate(market, config, notional_yen=100_000)
    summary = sim.summarize(trades, 100_000)
    assert summary.n > 30
    assert summary.mean_bp > 5
    assert summary.t > 3


# {
#   "責務": {"test_simulate_no_lag_loses_spread": "遅れのない記録では、気配の差の分だけ負けることを確かめる"},
#   "処理": ["遅れ0の記録を作る", "平均がマイナスで、およそ気配の差"],
#   "引数": {},
#   "戻り値": []
# }
def test_simulate_no_lag_loses_spread() -> None:
    ticks, tops = _synthetic(4, lag_ms=0, spread_bp=3.0, seed=1, drift_bp=0.5)
    market = sim.build_market(ticks, tops)
    assert market is not None
    trades = sim.simulate(market, sim.SimConfig(1000, 3.0, 10, 500))
    summary = sim.summarize(trades, 100_000)
    assert summary.n > 30
    assert summary.mean_bp < -1.5


# {
#   "責務": {"test_latency_beyond_lag_kills_edge": "注文の遅れが値動きの遅れより長いと、利益が消えることを確かめる"},
#   "処理": ["1秒遅れの記録で、遅れ2秒で模擬する", "平均がプラスにならない"],
#   "引数": {},
#   "戻り値": []
# }
def test_latency_beyond_lag_kills_edge() -> None:
    ticks, tops = _synthetic(4, lag_ms=1000, spread_bp=2.0, seed=2)
    market = sim.build_market(ticks, tops)
    assert market is not None
    fast = sim.summarize(sim.simulate(market, sim.SimConfig(1000, 4.0, 10, 200)), 1)
    slow = sim.summarize(sim.simulate(market, sim.SimConfig(1000, 4.0, 10, 2000)), 1)
    assert fast.mean_bp > 0
    assert slow.mean_bp < 0


# {
#   "責務": {"test_rolling_sigma_uses_past_only": "合図の基準のばらつきが、その時刻以降の値で変わらないことを確かめる"},
#   "処理": ["系列の後ろを変える", "前の部分のばらつきが同じ"],
#   "引数": {},
#   "戻り値": []
# }
def test_rolling_sigma_uses_past_only() -> None:
    rng = np.random.default_rng(3)
    values = rng.normal(size=500)
    changed = values.copy()
    changed[300:] *= 100
    a = sim._rolling_sigma(values, 50)
    b = sim._rolling_sigma(changed, 50)
    np.testing.assert_array_equal(a[:301], b[:301])
    assert np.isnan(a[:24]).all()


# {
#   "責務": {"test_carry_crossing": "日本時間6時をまたぐ建玉だけに持ち越し費用を数えることを確かめる"},
#   "処理": ["UTC20:59から21:01はまたぐ", "UTC21:01から21:02はまたがない"],
#   "引数": {},
#   "戻り値": []
# }
def test_carry_crossing() -> None:
    base = 1_796_083_200_000  # UTCの0時
    hour = 3_600_000
    assert sim._crosses_carry(base + 21 * hour - 60_000, base + 21 * hour + 60_000) == 1
    assert sim._crosses_carry(base + 21 * hour + 60_000, base + 21 * hour + 120_000) == 0


# {
#   "責務": {"test_evaluate_pair_selects_on_first_half": "前半で選び、後半で判定し、遅れの感度も出すことを確かめる"},
#   "処理": ["3秒遅れの8時間の記録で判定する", "通過し、選んだ条件の遅れは想定の値", "感度に2つの遅れがある"],
#   "引数": {},
#   "戻り値": []
# }
def test_evaluate_pair_selects_on_first_half() -> None:
    ticks, tops = _synthetic(8, lag_ms=3000, spread_bp=2.0, seed=4)
    market = sim.build_market(ticks, tops)
    assert market is not None
    split = int(market.times[len(market.times) // 2])
    result = sim.evaluate_pair(
        "BTC_JPY",
        market,
        split,
        latency_ms=500,
        sensitivity_ms=[200, 4000],
        notional_yen=100_000,
        fee_rate=0.0,
        trials=4,
    )
    assert result.chosen is not None and result.chosen.latency_ms == 500
    assert result.judge is not None and result.select is not None
    # 判定に使う後半の取引は、全部が境目より後に建てたもの
    assert result.passed
    assert set(result.sensitivity) == {200, 4000}
    assert result.sensitivity[4000].mean_bp < result.judge.mean_bp
    assert result.required_t == pytest.approx(sim.required_t(4))


# {
#   "責務": {"test_build_market_marks_quote_gaps": "気配の記録が30秒以上途切れた間は建てない格子にすることを確かめる"},
#   "処理": ["気配の行の間を60秒空ける", "その間の格子は建てない"],
#   "引数": {},
#   "戻り値": []
# }
def test_build_market_marks_quote_gaps() -> None:
    ticks = [(_T0 + i * 1000, _T0 + i * 1000, 100.0) for i in range(120)]
    tops = [(_T0, _T0, 99.0, 1.0, 101.0, 1.0), (_T0 + 60_000, _T0 + 60_000, 99.0, 1.0, 101.0, 1.0)]
    tops += [(_T0 + 60_000 + i * 500, 0, 99.0, 1.0, 101.0, 1.0) for i in range(1, 100)]
    market = sim.build_market(ticks, tops, step_ms=1000)
    assert market is not None
    assert not market.live[(market.times > _T0) & (market.times < _T0 + 60_000)].any()
    assert market.live[market.times > _T0 + 61_000].all()


# {
#   "責務": {"_run_with_store": "偽の配信と、差し替えた保存先で記録を動かす"},
#   "引数": {"store": "保存先", "seconds": "記録する秒数"},
#   "戻り値": ["進み具合"]
# }
def _run_with_store(store, seconds: float):
    trade = {"e": "trade", "s": "BTCUSDT", "T": 1, "p": "100", "q": "1", "m": False}

    @asynccontextmanager
    async def connect(url: str):
        yield _FakeSocket([json.dumps({"data": trade})] if "binance" in url else [])

    clock = iter(range(_T0, _T0 + 10_000_000, 150))
    return asyncio.run(
        asyncio.wait_for(
            run_recorder(
                store,
                {"BTC_JPY": "BTCUSDT"},
                duration_s=seconds,
                connect=connect,
                now_ms=lambda: next(clock),
            ),
            timeout=20,
        )
    )


# {
#   "責務": {"test_recorder_fails_loudly_when_saving_fails": "保存できなくなったら、黙らずに失敗する"},
#   "引数": {},
#   "戻り値": []
# }
def test_recorder_fails_loudly_when_saving_fails() -> None:
    class Broken:
        def write(self, rows):
            raise sqlite3.OperationalError("disk I/O error")

    started = time.monotonic()
    with pytest.raises(sqlite3.OperationalError, match="disk I/O"):
        _run_with_store(Broken(), seconds=15)
    # 指定の時間を待たずに終わります
    assert time.monotonic() - started < 10


# {
#   "責務": {"test_recorder_keeps_rows_while_database_is_locked": "他が書き込み中なら行を残して待つ"},
#   "引数": {},
#   "戻り値": []
# }
def test_recorder_keeps_rows_while_database_is_locked() -> None:
    class Busy:
        def __init__(self):
            self.calls = 0
            self.saved = []

        def write(self, rows):
            self.calls += 1
            if self.calls == 1:
                raise sqlite3.OperationalError("database is locked")
            self.saved.extend(rows)
            return len(rows)

    store = Busy()
    stats = _run_with_store(store, seconds=2.5)
    assert store.calls >= 2 and len(store.saved) == 1 and stats.written == 1


# {
#   "責務": {"test_failed_write_does_not_drop_retried_quotes": "失敗した気配は、重複と見なさない"},
#   "引数": {"tmp_path": "作業フォルダ"},
#   "戻り値": []
# }
def test_failed_write_does_not_drop_retried_quotes(tmp_path) -> None:
    top = Top("BTC_JPY", _T0, _T0, 99.0, 1.0, 101.0, 1.0)
    with LeadLagStore(tmp_path / "ll.sqlite3") as store:
        other = sqlite3.connect(tmp_path / "ll.sqlite3")
        other.execute("BEGIN EXCLUSIVE")
        store._conn.execute("PRAGMA busy_timeout=0")
        with pytest.raises(sqlite3.OperationalError):
            store.write([top])
        other.rollback()
        other.close()
        assert store.write([top]) == 1
