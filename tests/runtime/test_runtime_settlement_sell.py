"""決済日の売りの脚(仮想口座)のテストです。合成の気配と指定の時刻だけを使います。"""

import datetime as dt
import shutil
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from fx_trader.cli import build_parser
from fx_trader.config import ConfigError
from fx_trader.ledger import records as led
from fx_trader.ledger.journal import load
from fx_trader.models import Quote
from fx_trader.modes.config import load_modes_config
from fx_trader.predict.backtest import Costs
from fx_trader.predict.config import load_predict_config
from fx_trader.runtime import app
from fx_trader.runtime.settlement_sell import SettlementLeg, load_settlement_settings
from fx_trader.storage import Store

ROOT = Path(__file__).parent.parent.parent
CONFIG = ROOT / "config" / "virtual_settlement.toml"
PRICES = {"USD_JPY": 150.0, "EUR_JPY": 170.0, "GBP_JPY": 200.0, "CHF_JPY": 180.0}
# 2026-12-10(木)は五十日、2026-12-09は対象外、2026-12-25は五十日だがFXの休場日
SETTLE, PLAIN, HOLIDAY = dt.date(2026, 12, 10), dt.date(2026, 12, 9), dt.date(2026, 12, 25)


# {
#   "責務": {"at": "日本時間の日付と時刻をミリ秒にする"},
#   "引数": {"day": "日付", "clock": "時:分:秒"},
#   "戻り値": {"ts_ms": "UTCのエポックミリ秒"}
# }
def at(day: dt.date, clock: str) -> int:
    moment = dt.datetime.combine(day, dt.time.fromisoformat(clock), ZoneInfo("Asia/Tokyo"))
    return int(moment.timestamp() * 1000)


# {
#   "責務": {"Market": "合成の気配を持ち、指定の範囲を返す"},
#   "フィールド": {"rows": "気配の一覧"}
# }
class Market:
    def __init__(self) -> None:
        self.rows: list[Quote] = []

    # {
    #   "責務": {"add": "全部の組の気配を1つずつ足す"},
    #   "引数": {"ts_ms": "時刻", "move": "価格の倍率", "pairs": "足す組"},
    #   "戻り値": []
    # }
    def add(self, ts_ms: int, move: float = 1.0, pairs=tuple(PRICES)) -> None:
        for pair in pairs:
            bid = Decimal(str(round(PRICES[pair] * move, 4)))
            self.rows.append(Quote("gmo_fx", pair, ts_ms, bid, bid + Decimal("0.003")))

    # {
    #   "責務": {"fetch": "取得元と銘柄の、半開の範囲の気配を返す"},
    #   "引数": {"source": "取得元", "symbol": "銘柄", "start": "開始", "end": "終了(含まない)"},
    #   "戻り値": {"quotes": "時刻順の気配"}
    # }
    def fetch(self, source: str, symbol: str, start: int, end: int) -> list[Quote]:
        found = [q for q in self.rows if q.symbol == symbol and start <= q.ts_ms < end]
        return sorted(found, key=lambda q: q.ts_ms)


# {
#   "責務": {"make_leg": "一時の記録を使う脚を作る"},
#   "引数": {"store": "記録", "market": "合成の気配", "blocked": "新規の建てを止める関数"},
#   "戻り値": {"leg": "脚"}
# }
def make_leg(store: Store, market: Market, blocked=lambda: False) -> SettlementLeg:
    return SettlementLeg(
        store,
        load_settlement_settings(CONFIG),
        market.fetch,
        load_modes_config(ROOT / "config" / "modes.toml"),
        Costs(0.00002, 0.0),
        ("01-01", "01-02", "01-03", "12-25"),
        blocked=blocked,
    )


# {
#   "責務": {"run_day": "仲値の前から返しの後まで、秒ごとの気配で脚を進める"},
#   "引数": {"leg": "脚", "market": "気配", "day": "日付", "exit_move": "返しの前の価格の倍率"},
#   "戻り値": []
# }
def run_day(leg: SettlementLeg, market: Market, day: dt.date, exit_move: float = 0.999) -> None:
    for offset in range(-3, 16):
        ts = at(day, "09:55:00") + offset * 1000
        market.add(ts)
        leg.tick(ts)
    for offset in range(-3, 16):
        ts = at(day, "10:10:00") + offset * 1000
        market.add(ts, exit_move)
        leg.tick(ts)


@pytest.fixture
def store(tmp_path):
    with Store(tmp_path / "ledger.sqlite3") as opened:
        yield opened


def test_settings_come_from_the_frozen_allocator_values():
    s = load_settlement_settings(CONFIG)
    assert (s.capital_jpy, s.cap, s.day_budget_jpy, s.latency_ms) == (100_000, 10.0, 5000, 1000)
    assert set(s.pairs) == set(PRICES)
    assert (s.exit_s, s.lot, s.order_leverage, s.worst_day_floor_jpy) == (900, 100, 25.0, -5000)


def test_settlement_day_sells_and_buys_back_and_records_to_the_ledger(store):
    market = Market()
    leg = make_leg(store, market)
    run_day(leg, market, SETTLE)
    trades = load(store, led.Trade)
    assert {t.symbol for t in trades} == set(PRICES) and len(trades) == 4
    for t in trades:
        assert (t.account_id, t.account, t.asset, t.side) == (
            "settle-sell",
            "virtual",
            "fx",
            "sell",
        )
        # 判断の1000ms後の気配で約定し、返しの時刻の1000ms後に返す
        assert t.entry_ms == at(SETTLE, "09:55:01")
        assert t.exit_ms == at(SETTLE, "10:10:01")
        assert t.qty % 100 == 0 and t.pnl > 0 and t.leverage == 25.0
    assert sum(t.qty * t.entry_price for t in trades) <= 1_000_000
    assert sum(t.qty * t.entry_price / t.leverage for t in trades) <= 100_000
    assert len(load(store, led.Fill)) == 8
    assert all(o.account_id == "settle-sell" for o in load(store, led.Order))


@pytest.mark.parametrize("day", [PLAIN, HOLIDAY])
def test_other_days_and_fx_holidays_place_nothing(store, day):
    market = Market()
    leg = make_leg(store, market)
    run_day(leg, market, day)
    assert load(store, led.Order) == []


def test_a_late_start_or_a_stale_pair_skips_the_day(store):
    market = Market()
    leg = make_leg(store, market)
    market.add(at(SETTLE, "09:54:30"), pairs=("CHF_JPY",))
    for clock in ("09:55:00", "09:55:01"):
        market.add(at(SETTLE, clock), pairs=("USD_JPY", "EUR_JPY", "GBP_JPY"))
        leg.tick(at(SETTLE, clock))
    market.add(at(SETTLE, "09:55:06"))
    leg.tick(at(SETTLE, "09:55:06"))
    assert load(store, led.Order) == []


def test_the_size_ignores_quotes_after_the_decision(store, tmp_path):
    market = Market()
    market.add(at(SETTLE, "09:54:59"))
    market.add(at(SETTLE, "09:55:03"), move=1.5)
    leg = make_leg(store, market)
    leg.tick(at(SETTLE, "09:55:00"))
    units = {o.symbol: o.qty for o in load(store, led.Order)}
    assert units["USD_JPY"] == 1600 and units["GBP_JPY"] == 1200


def test_an_unfilled_entry_is_canceled_and_not_filled_late(store):
    market = Market()
    market.add(at(SETTLE, "09:55:00"))
    leg = make_leg(store, market)
    leg.tick(at(SETTLE, "09:55:00"))
    market.add(at(SETTLE, "09:56:00"))
    leg.tick(at(SETTLE, "09:56:00"))
    assert load(store, led.Fill) == []
    assert leg.finished is False
    leg.request_stop(at(SETTLE, "09:56:01"))
    leg.tick(at(SETTLE, "09:56:01"))
    assert leg.finished


def test_a_restart_inside_the_window_does_not_enter_twice(store):
    market = Market()
    market.add(at(SETTLE, "09:55:00"))
    make_leg(store, market).tick(at(SETTLE, "09:55:00"))
    before = len(load(store, led.Order))
    make_leg(store, market).tick(at(SETTLE, "09:55:02"))
    assert len(load(store, led.Order)) == before


def test_a_blocked_leg_does_not_enter(store):
    market = Market()
    leg = make_leg(store, market, blocked=lambda: True)
    run_day(leg, market, SETTLE)
    assert load(store, led.Order) == []


def test_the_stop_loses_about_the_day_budget_and_halts_the_next_event(store):
    market = Market()
    leg = make_leg(store, market)
    for offset in range(0, 4):
        ts = at(SETTLE, "09:55:00") + offset * 1000
        market.add(ts)
        leg.tick(ts)
    for offset in range(0, 6):
        ts = at(SETTLE, "09:57:00") + offset * 1000
        market.add(ts, 1.02)
        leg.tick(ts)
    trades = load(store, led.Trade)
    assert len(trades) == 4 and all(t.exit_reason == "stop" for t in trades)
    assert sum(t.pnl for t in trades) < -5000
    before = len(load(store, led.Order))
    run_day(leg, market, dt.date(2026, 12, 15))
    assert len(load(store, led.Order)) == before


@pytest.mark.parametrize("line", ["order_leverage = 26.0", "lot = 0", "account_id = 'main'"])
def test_bad_settings_are_rejected(tmp_path, line):
    shutil.copy(ROOT / "config" / "allocator_forward.toml", tmp_path)
    shutil.copy(ROOT / "config" / "flow_frozen.toml", tmp_path)
    key = line.split(" = ")[0]
    text = CONFIG.read_text(encoding="utf-8")
    kept = [row for row in text.splitlines() if not row.startswith(key + " ")]
    path = tmp_path / "virtual_settlement.toml"
    path.write_text("\n".join([*kept, line]), encoding="utf-8")
    with pytest.raises(ConfigError):
        load_settlement_settings(path)


def test_run_virtual_does_not_enable_the_leg_by_default():
    assert build_parser().parse_args(["run-virtual"]).settlement is None
    services = (ROOT / "config" / "services.toml").read_text(encoding="utf-8")
    assert "--settlement" not in services


# {
#   "責務": {"test_run_virtual_trades_the_leg": "run_virtual の運転で脚が建てて返し、記録に残る"},
#   "処理": [
#     "版の無い運転に脚を付け、偽の時計で仲値の前から返しの後まで進める",
#     "停止の操作で終える"
#   ],
#   "引数": {"tmp_path": "一時のフォルダ"},
#   "戻り値": []
# }
def test_run_virtual_trades_the_leg(tmp_path):
    db = tmp_path / "market.sqlite3"
    clock = {"now": at(SETTLE, "09:54:58")}
    jumps = [at(SETTLE, "10:09:58")]

    def sleep(seconds: float) -> None:
        clock["now"] += 1000
        if clock["now"] == at(SETTLE, "09:55:10"):
            clock["now"] = jumps.pop()
        if clock["now"] >= at(SETTLE, "10:10:05"):
            raise KeyboardInterrupt
        market = Market()
        market.add(clock["now"])
        with Store(db) as writer:
            writer.insert_quotes(market.rows)

    # 停止の後の待ちは、割り込みを出さない時計だけで進める
    def guarded(seconds: float) -> None:
        if clock["now"] >= at(SETTLE, "10:10:05"):
            clock["now"] += 1000
        else:
            sleep(seconds)

    code = app.run_virtual(
        db_path=db,
        status_path=tmp_path / "status.sqlite3",
        models_root=tmp_path / "models",
        versions=[],
        clock=lambda: clock["now"],
        sleep=guarded,
        predict_config=load_predict_config(ROOT / "config" / "predict.toml"),
        modes_config=load_modes_config(ROOT / "config" / "modes.toml"),
        fx_holidays=("12-25",),
        idle_symbols=[("gmo_crypto", "BTC")],
        settlement=load_settlement_settings(CONFIG),
    )
    assert code == 0
    with Store(db) as store:
        trades = load(store, led.Trade)
    assert len(trades) == 4 and {t.account_id for t in trades} == {"settle-sell"}
