"""決済日の売りの脚(仮想口座)のテストです。合成の気配と指定の時刻だけを使います。"""

import datetime as dt
import shutil
import sqlite3
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from fx_trader.cli import build_parser
from fx_trader.config import ConfigError
from fx_trader.ledger import records as led
from fx_trader.ledger.journal import load, save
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
#   "処理": ["日本時間の日時を組み立てて、ミリ秒にする"],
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
    #   "処理": ["組ごとに買値と、0.003上の売値の気配を足す"],
    #   "引数": {"ts_ms": "時刻", "move": "価格の倍率", "pairs": "足す組"},
    #   "戻り値": []
    # }
    def add(self, ts_ms: int, move: float = 1.0, pairs=tuple(PRICES)) -> None:
        for pair in pairs:
            bid = Decimal(str(round(PRICES[pair] * move, 4)))
            self.rows.append(Quote("gmo_fx", pair, ts_ms, bid, bid + Decimal("0.003")))

    # {
    #   "責務": {"fetch": "取得元と銘柄の、半開の範囲の気配を返す"},
    #   "処理": ["銘柄と範囲で絞り、時刻順に並べる"],
    #   "引数": {"source": "取得元", "symbol": "銘柄", "start": "開始", "end": "終了(含まない)"},
    #   "戻り値": {"quotes": "時刻順の気配"}
    # }
    def fetch(self, source: str, symbol: str, start: int, end: int) -> list[Quote]:
        found = [q for q in self.rows if q.symbol == symbol and start <= q.ts_ms < end]
        return sorted(found, key=lambda q: q.ts_ms)


# {
#   "責務": {"make_leg": "一時の記録を使う脚を作る"},
#   "処理": ["固定値と合成の気配で脚を組み立てる"],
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
#   "処理": ["建ての時刻と返しの時刻の前後を、1秒ずつ進める"],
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


# {
#   "責務": {"store": "一時の記録の保存先を渡す"},
#   "処理": ["一時のフォルダに開き、終わりに閉じる"],
#   "引数": {"tmp_path": "pytestが渡す値"},
#   "戻り値": []
# }
@pytest.fixture
def store(tmp_path):
    with Store(tmp_path / "ledger.sqlite3") as opened:
        yield opened


# {
#   "責務": {
#     "test_settings_come_from_the_frozen_allocator_values":
#       "固定値が前向き記録の値と同じことを確かめる"
#   },
#   "処理": ["読んだ値を比べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_settings_come_from_the_frozen_allocator_values():
    s = load_settlement_settings(CONFIG)
    assert (s.capital_jpy, s.cap, s.day_budget_jpy, s.latency_ms) == (100_000, 10.0, 5000, 1000)
    assert set(s.pairs) == set(PRICES)
    assert (s.exit_s, s.lot, s.order_leverage, s.worst_day_floor_jpy) == (900, 100, 25.0, -5000)


# {
#   "責務": {
#     "test_settlement_day_sells_and_buys_back_and_records_to_the_ledger":
#       "決済日の建てと返しと記録を確かめる"
#   },
#   "処理": ["1日を進めて、取引、約定、注文、上限を調べる"],
#   "引数": {"store": "pytestが渡す値"},
#   "戻り値": []
# }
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
    # 通常時の返しの理由は horizon のまま
    assert {t.exit_reason for t in trades} == {"horizon"}


# {
#   "責務": {
#     "test_other_days_and_fx_holidays_place_nothing":
#       "対象外の日と休場日に注文が無いことを確かめる"
#   },
#   "処理": ["1日を進めて注文を調べる"],
#   "引数": {"store": "pytestが渡す値", "day": "pytestが渡す値"},
#   "戻り値": []
# }
@pytest.mark.parametrize("day", [PLAIN, HOLIDAY])
def test_other_days_and_fx_holidays_place_nothing(store, day):
    market = Market()
    leg = make_leg(store, market)
    run_day(leg, market, day)
    assert load(store, led.Order) == []


# {
#   "責務": {
#     "test_a_late_start_or_a_stale_pair_skips_the_day":
#       "古い気配と遅い開始では建てないことを確かめる"
#   },
#   "処理": ["1組を古くし、期限の後に気配を足す"],
#   "引数": {"store": "pytestが渡す値"},
#   "戻り値": []
# }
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


# {
#   "責務": {
#     "test_the_size_ignores_quotes_after_the_decision":
#       "大きさが未来の気配に依らないことを確かめる"
#   },
#   "処理": ["判断より後に高い気配を置いて数量を調べる"],
#   "引数": {"store": "pytestが渡す値", "tmp_path": "pytestが渡す値"},
#   "戻り値": []
# }
def test_the_size_ignores_quotes_after_the_decision(store, tmp_path):
    market = Market()
    market.add(at(SETTLE, "09:54:59"))
    market.add(at(SETTLE, "09:55:03"), move=1.5)
    leg = make_leg(store, market)
    leg.tick(at(SETTLE, "09:55:00"))
    units = {o.symbol: o.qty for o in load(store, led.Order)}
    assert units["USD_JPY"] == 1600 and units["GBP_JPY"] == 1200


# {
#   "責務": {
#     "test_an_unfilled_entry_is_canceled_and_not_filled_late":
#       "期限を過ぎた注文が約定しないことを確かめる"
#   },
#   "処理": ["遅い気配を足し、停止まで進める"],
#   "引数": {"store": "pytestが渡す値"},
#   "戻り値": []
# }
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


# {
#   "責務": {
#     "test_a_restart_inside_the_window_does_not_enter_twice":
#       "再起動で二重に建てないことを確かめる"
#   },
#   "処理": ["同じ記録で脚を2回作る"],
#   "引数": {"store": "pytestが渡す値"},
#   "戻り値": []
# }
def test_a_restart_inside_the_window_does_not_enter_twice(store):
    market = Market()
    market.add(at(SETTLE, "09:55:00"))
    make_leg(store, market).tick(at(SETTLE, "09:55:00"))
    before = len(load(store, led.Order))
    make_leg(store, market).tick(at(SETTLE, "09:55:02"))
    assert len(load(store, led.Order)) == before


# {
#   "責務": {
#     "test_a_blocked_leg_does_not_enter":
#       "止められた脚が建てないことを確かめる"
#   },
#   "処理": ["止める関数を真にして1日を進める"],
#   "引数": {"store": "pytestが渡す値"},
#   "戻り値": []
# }
def test_a_blocked_leg_does_not_enter(store):
    market = Market()
    leg = make_leg(store, market, blocked=lambda: True)
    run_day(leg, market, SETTLE)
    assert load(store, led.Order) == []


# {
#   "責務": {
#     "test_the_stop_loses_about_the_day_budget_and_halts_the_next_event":
#       "逆指値の損と停止の床を確かめる"
#   },
#   "処理": ["価格を2%上げ、次の決済日も進める"],
#   "引数": {"store": "pytestが渡す値"},
#   "戻り値": []
# }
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


# {
#   "責務": {
#     "test_bad_settings_are_rejected":
#       "範囲外の設定を拒むことを確かめる"
#   },
#   "処理": ["1行を書き換えて読み込む"],
#   "引数": {"tmp_path": "pytestが渡す値", "line": "pytestが渡す値"},
#   "戻り値": []
# }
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


# {
#   "責務": {
#     "test_run_virtual_does_not_enable_the_leg_by_default":
#       "指定しなければ脚が動かないことを確かめる"
#   },
#   "処理": ["引数の既定と常駐の一覧を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_run_virtual_does_not_enable_the_leg_by_default():
    assert build_parser().parse_args(["run-virtual"]).settlement is None
    services = (ROOT / "config" / "services.toml").read_text(encoding="utf-8")
    assert "--settlement" not in services


# {
#   "責務": {
#     "test_run_virtual_trades_the_leg":
#       "run_virtual の運転で脚が建てて返し、記録に残る"
#   },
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

    # {
    #   "責務": {"sleep": "偽の時計を1秒進めて気配を書く"},
    #   "処理": ["仲値の後は返しの前へ飛び、終わりで割り込みを出す"],
    #   "引数": {"seconds": "待つ秒(使わない)"},
    #   "戻り値": []
    # }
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

    # {
    #   "責務": {"guarded": "割り込みは1回だけにして待つ"},
    #   "処理": ["停止の後は時計だけを進める"],
    #   "引数": {"seconds": "待つ秒"},
    #   "戻り値": []
    # }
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


# {
#   "責務": {
#     "test_an_emergency_leg_does_not_enter":
#       "緊急停止中の脚は、決済日の建てを1件も送らないことを確かめる"
#   },
#   "処理": ["緊急停止にしてから1日を進め、注文が無いことを調べる"],
#   "引数": {"store": "pytestが渡す値"},
#   "戻り値": []
# }
def test_an_emergency_leg_does_not_enter(store):
    market = Market()
    leg = make_leg(store, market)
    leg.trader.emergency_stop("ledger_write_failed", "記録を書けません", at(SETTLE, "09:50:00"))
    run_day(leg, market, SETTLE)
    assert load(store, led.Order) == []
    assert leg.account.list_positions() == ()


# {
#   "責務": {
#     "test_an_emergency_leg_still_returns_at_the_exit_time":
#       "建てた後に緊急停止になっても、返しの時刻に建玉を返すことを確かめる"
#   },
#   "処理": [
#     "仲値の直後に建て、建玉が4件あることを確かめる",
#     "緊急停止にしてから、返しの時刻まで進める",
#     "建玉が0件になり、返しの取引が4件記録されることを確かめる"
#   ],
#   "引数": {"store": "pytestが渡す値"},
#   "戻り値": []
# }
def test_an_emergency_leg_still_returns_at_the_exit_time(store):
    market = Market()
    leg = make_leg(store, market)
    for offset in range(-3, 4):
        ts = at(SETTLE, "09:55:00") + offset * 1000
        market.add(ts)
        leg.tick(ts)
    assert len(leg.account.list_positions()) == 4
    leg.trader.emergency_stop("ledger_write_failed", "記録を書けません", at(SETTLE, "09:55:04"))
    for offset in range(-3, 16):
        ts = at(SETTLE, "10:10:00") + offset * 1000
        market.add(ts, 0.999)
        leg.tick(ts)
    assert leg.account.list_positions() == ()
    trades = load(store, led.Trade)
    assert len(trades) == 4
    assert {t.exit_reason for t in trades} == {"unprotected"}


# {
#   "責務": {"tick_range": "基準の時刻の前後を1秒ずつ、指定の脚で進める"},
#   "処理": ["秒ごとに気配を足して tick する"],
#   "引数": {
#     "leg": "脚", "market": "気配", "base": "基準の時刻",
#     "start": "開始の秒", "end": "終了の秒(含まない)",
#     "move": "価格の倍率"
#   },
#   "戻り値": []
# }
def tick_range(leg, market, base: int, start: int, end: int, move: float = 1.0) -> None:
    for offset in range(start, end):
        ts = base + offset * 1000
        market.add(ts, move)
        leg.tick(ts)


# {
#   "責務": {"outcome": "取引の、再起動で変わってはいけない値を取り出す"},
#   "処理": ["銘柄順に、数量、価格、損益、時刻、理由を並べる"],
#   "引数": {"store": "記録"},
#   "戻り値": {"rows": "取引の値の一覧"}
# }
def outcome(store: Store) -> list[tuple]:
    return sorted(
        (
            t.symbol,
            t.qty,
            t.entry_ms,
            t.exit_ms,
            t.entry_price,
            t.exit_price,
            t.cost,
            t.pnl,
            t.exit_reason,
        )
        for t in load(store, led.Trade)
    )


# {
#   "責務": {
#     "test_a_crash_while_holding_returns_the_same_as_no_crash":
#       "建玉がある間に落ちて作り直しても、落ちない日と同じ取引と残高になることを確かめる"
#   },
#   "処理": [
#     "落ちない1日を別の記録で進める",
#     "止める処理を呼ばずに脚を作り直し、戻った建玉と残高を比べてから返しまで進める"
#   ],
#   "引数": {"store": "pytestが渡す値", "tmp_path": "pytestが渡す値"},
#   "戻り値": []
# }
def test_a_crash_while_holding_returns_the_same_as_no_crash(store, tmp_path):
    entry, leave = at(SETTLE, "09:55:00"), at(SETTLE, "10:10:00")
    with Store(tmp_path / "whole.sqlite3") as whole_store:
        market = Market()
        whole = make_leg(whole_store, market)
        tick_range(whole, market, entry, -3, 16)
        tick_range(whole, market, leave, -3, 16, 0.999)
        expected, cash = outcome(whole_store), whole.account.get_balance().cash
    market = Market()
    first = make_leg(store, market)
    tick_range(first, market, entry, -3, 6)
    second = make_leg(store, market)
    held = {(p.symbol, p.units, p.entry_price, p.entry_ms, p.margin)
            for p in first.account.list_positions()}  # fmt: skip
    assert len(held) == 4
    assert held == {(p.symbol, p.units, p.entry_price, p.entry_ms, p.margin)
                    for p in second.account.list_positions()}  # fmt: skip
    assert second.account.get_balance().cash == pytest.approx(first.account.get_balance().cash)
    assert second.account.get_balance().cash < 100_000
    orders = len(load(store, led.Order))
    tick_range(second, market, entry, 6, 16)
    # 建ての注文は増えず、逆指値だけを置き直す
    assert [o for o in load(store, led.Order)[orders:] if o.kind != "stop"] == []
    tick_range(second, market, leave, -3, 16, 0.999)
    assert outcome(store) == expected
    assert {row[-1] for row in expected} == {"horizon"}
    assert second.account.get_balance().cash == pytest.approx(cash)
    # 次に作り直しても、残高は元手ではなく損益を引き継ぐ
    third = make_leg(store, market)
    gained = sum(t.pnl for t in load(store, led.Trade))
    assert third.account.list_positions() == ()
    assert third.account.get_balance().cash == pytest.approx(100_000 + gained)


# {
#   "責務": {
#     "test_a_restart_after_the_exit_time_returns_at_the_next_quote":
#       "返しの時刻を過ぎてから戻ると、次の気配で返すことを確かめる"
#   },
#   "処理": ["建てた後に作り直し、返しの時刻より後だけを進める"],
#   "引数": {"store": "pytestが渡す値"},
#   "戻り値": []
# }
def test_a_restart_after_the_exit_time_returns_at_the_next_quote(store):
    market = Market()
    tick_range(make_leg(store, market), market, at(SETTLE, "09:55:00"), 0, 4)
    leg = make_leg(store, market)
    tick_range(leg, market, at(SETTLE, "11:00:00"), 0, 6)
    trades = load(store, led.Trade)
    assert len(trades) == 4 and {t.exit_reason for t in trades} == {"horizon"}
    assert leg.account.list_positions() == ()


# {
#   "責務": {
#     "test_the_stop_price_survives_a_restart_and_ids_do_not_collide":
#       "再起動の後も逆指値が効き、先に返した取引を上書きしないことを確かめる"
#   },
#   "処理": [
#     "1組だけを逆指値で返してから作り直す",
#     "残りを逆指値の水準の上まで動かし、4件の取引が別々に残ることを調べる"
#   ],
#   "引数": {"store": "pytestが渡す値"},
#   "戻り値": []
# }
def test_the_stop_price_survives_a_restart_and_ids_do_not_collide(store):
    market = Market()
    first = make_leg(store, market)
    base = at(SETTLE, "09:55:00")
    tick_range(first, market, base, 0, 4)
    for offset in range(4, 8):
        ts = base + offset * 1000
        market.add(ts, 1.02, pairs=("USD_JPY",))
        market.add(ts, pairs=("EUR_JPY", "GBP_JPY", "CHF_JPY"))
        first.tick(ts)
    assert len(load(store, led.Trade)) == 1
    second = make_leg(store, market)
    tick_range(second, market, at(SETTLE, "09:57:00"), 0, 3)
    assert len(second.account.list_positions()) == 3
    tick_range(second, market, at(SETTLE, "09:58:00"), 0, 6, 1.02)
    trades = load(store, led.Trade)
    assert len(trades) == 4 and {t.exit_reason for t in trades} == {"stop"}
    assert len({t.trade_id for t in trades}) == 4
    assert {t.symbol for t in trades} == set(PRICES)


# {
#   "責務": {
#     "test_a_position_without_a_recorded_stop_is_closed":
#       "逆指値の記録が無い建玉は、守れないので決済することを確かめる"
#   },
#   "処理": ["約定と建ての注文だけの記録を作り、脚を進める"],
#   "引数": {"store": "pytestが渡す値"},
#   "戻り値": []
# }
def test_a_position_without_a_recorded_stop_is_closed(store):
    ts = at(SETTLE, "09:55:01")
    save(store, [entry_order("e1", "filled", ts), entry_fill("e1", ts)])
    market = Market()
    leg = make_leg(store, market)
    tick_range(leg, market, at(SETTLE, "09:57:00"), 0, 5)
    trades = load(store, led.Trade)
    assert [t.exit_reason for t in trades] == ["unprotected"]
    assert leg.account.list_positions() == ()


# {
#   "責務": {"entry_order": "この脚の建ての注文の記録を作る"},
#   "処理": ["USD_JPYの売りの注文を作る"],
#   "引数": {"order_id": "注文番号", "state": "状態", "ts_ms": "時刻"},
#   "戻り値": {"order": "記録の注文"}
# }
def entry_order(order_id: str, state: str, ts_ms: int) -> led.Order:
    return led.Order(
        order_id, "virtual", "USD_JPY", "fx", "sell", 1600, 25.0, "entry", state, ts_ms, None,
        None, "settle-sell",
    )  # fmt: skip


# {
#   "責務": {"entry_fill": "この脚の建ての約定の記録を作る"},
#   "処理": ["USD_JPYの売りの約定を作る"],
#   "引数": {"order_id": "注文番号", "ts_ms": "時刻"},
#   "戻り値": {"fill": "記録の約定"}
# }
def entry_fill(order_id: str, ts_ms: int) -> led.Fill:
    return led.Fill(
        f"f-{order_id}@{ts_ms}", order_id, "virtual", "USD_JPY", "sell", 1600, 150.0, 4.8, ts_ms,
        None, "settle-sell",
    )  # fmt: skip


# {
#   "責務": {
#     "test_an_inconsistent_or_broken_ledger_blocks_new_entries":
#       "記録が読めないか食い違う時は、例外にせず建てないことを確かめる"
#   },
#   "処理": [
#     "壊れた行、約定の無い約定済みの注文、同じ組の2件の未決済を、それぞれ記録に置く",
#     "決済日を進めて、注文が増えないことを調べる"
#   ],
#   "引数": {"store": "pytestが渡す値", "case": "pytestが渡す値"},
#   "戻り値": []
# }
@pytest.mark.parametrize("case", ["broken_row", "filled_without_fill", "double_position"])
def test_an_inconsistent_or_broken_ledger_blocks_new_entries(store, case):
    ts = at(SETTLE, "09:00:00")
    if case == "broken_row":
        store.append_ledger([("order", "x", {"order_id": "x"})])
    elif case == "filled_without_fill":
        save(store, [entry_order("e1", "filled", ts)])
    else:
        for name in ("e1", "e2"):
            save(store, [entry_order(name, "filled", ts), entry_fill(name, ts)])
    before = len(store.ledger_rows("order"))
    market = Market()
    leg = make_leg(store, market)
    run_day(leg, market, SETTLE)
    assert len(store.ledger_rows("order")) == before
    assert leg.account.list_positions() == ()
    assert leg.trader.emergency


# {
#   "責務": {
#     "test_an_unreadable_ledger_blocks_new_entries":
#       "記録の読み込みが失敗する時は、建てないことを確かめる"
#   },
#   "処理": ["読み込みを失敗させて脚を作り、決済日を進める"],
#   "引数": {"store": "pytestが渡す値", "monkeypatch": "pytestが渡す値"},
#   "戻り値": []
# }
def test_an_unreadable_ledger_blocks_new_entries(store, monkeypatch):
    real = store.ledger_rows

    # {
    #   "責務": {"fail": "約定の読み込みだけを失敗させる"},
    #   "処理": ["約定なら例外を出し、他は本物を呼ぶ"],
    #   "引数": {"kind": "記録の種類"},
    #   "戻り値": {"rows": "記録の行"}
    # }
    def fail(kind: str):
        if kind == "fill":
            raise sqlite3.OperationalError("disk I/O error")
        return real(kind)

    monkeypatch.setattr(store, "ledger_rows", fail)
    market = Market()
    leg = make_leg(store, market)
    run_day(leg, market, SETTLE)
    assert real("order") == []
