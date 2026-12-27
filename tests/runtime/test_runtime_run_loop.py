import pytest
from runtime_data import START, Market, config, providers, target

from fx_trader.models import MINUTE_MS
from fx_trader.runtime.runtime import Runtime, Target, run_loop
from fx_trader.status.store import StatusStore
from fx_trader.storage import Store


@pytest.fixture
def ledger(tmp_path):
    with Store(tmp_path / "fx.sqlite3") as opened:
        yield opened


@pytest.fixture
def status(tmp_path):
    with StatusStore(tmp_path / "status.sqlite3") as opened:
        yield opened


class Clock:
    """呼ばれるたびに1分進む時刻"""

    def __init__(self, now_ms=START):
        self.now_ms = now_ms - MINUTE_MS

    def __call__(self):
        self.now_ms += MINUTE_MS
        return self.now_ms


def make(ledger, status, market=None):
    return Runtime(ledger, status, config(), [target()], providers(market or Market()))


def test_a_runtime_needs_targets_of_one_source(ledger, status):
    mixed = [target(), Target("BTC", "gmo_crypto", "v-btc", 15, 15)]
    with pytest.raises(ValueError):
        Runtime(ledger, status, config(), mixed, providers(Market()))
    with pytest.raises(ValueError):
        Runtime(ledger, status, config(), [], providers(Market()))


def test_run_loop_closes_positions_before_it_stops(ledger, status):
    runtime = make(ledger, status)
    runtime.start(START)
    slept = []

    def sleep(seconds):
        slept.append(seconds)

    def should_stop():
        return len(slept) >= 5

    ticks = run_loop(runtime, Clock(), sleep, tick_s=1.0, should_stop=should_stop)
    # 5回目に停止の指示を受け、決済の約定を待ってから止まる
    assert 5 < ticks <= 9 and runtime.finished
    assert runtime.account.list_positions() == ()
    _, snapshot = status.snapshot()
    assert "runtime_stopped" in {item.code for item in snapshot.alerts}


def test_run_loop_gives_up_waiting_for_a_close(ledger, status):
    market = Market()
    runtime = make(ledger, status, market)
    runtime.start(START)
    clock = Clock()
    run_loop(runtime, clock, lambda seconds: None, max_ticks=4)
    market.fail = True
    # 価格が届かないと建玉を閉じられないので、待ちの上限で止まる
    ticks = run_loop(runtime, clock, lambda s: None, should_stop=lambda: True, drain_s=120)
    assert 2 <= ticks <= 4 and not runtime.finished


def test_run_loop_reports_a_failing_tick_and_gives_up_after_the_limit(ledger, status):
    runtime = make(ledger, status)
    runtime.start(START)
    failures = []

    def broken(now_ms):
        failures.append(now_ms)
        raise RuntimeError("想定外")

    runtime.tick = broken
    with pytest.raises(RuntimeError):
        run_loop(runtime, Clock(), lambda seconds: None, max_faults=3)
    assert len(failures) == 3
    assert "runtime_error" in {item.code for item in runtime.trader.emergencies}
    _, snapshot = status.snapshot()
    errors = [item for item in snapshot.alerts if item.code == "runtime_error"]
    assert errors and errors[0].level == "critical"


def test_a_failing_tick_followed_by_a_good_one_resets_the_count(ledger, status):
    runtime = make(ledger, status)
    runtime.start(START)
    good = runtime.tick
    state = {"calls": 0}

    def flaky(now_ms):
        state["calls"] += 1
        if state["calls"] % 2:
            raise RuntimeError("想定外")
        good(now_ms)

    runtime.tick = flaky
    assert run_loop(runtime, Clock(), lambda seconds: None, max_faults=2, max_ticks=10) == 10


def test_giving_up_after_the_limit_leaves_an_exit_note_on_the_status(ledger, status):
    # 上限に達して止まる時、終了の理由を通知として状態に残すことを確かめる
    runtime = make(ledger, status)
    runtime.start(START)

    def broken(now_ms):
        raise RuntimeError("想定外")

    runtime.tick = broken
    with pytest.raises(RuntimeError):
        run_loop(runtime, Clock(), lambda seconds: None, max_faults=2)
    _, snapshot = status.snapshot()
    exits = [item for item in snapshot.alerts if item.code == "runtime_fault_exit"]
    assert exits and exits[0].level == "critical"
    assert "RuntimeError" in exits[0].message
    assert "監視されません" in exits[0].message
