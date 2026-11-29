import math
from dataclasses import asdict

import numpy as np
import pytest
from runtime_data import (
    HOUR_MS,
    START,
    SYMBOL,
    Market,
    config,
    predictor,
    providers,
    run,
    target,
)

from fx_trader.ledger.analytics import by_account, trade_metrics
from fx_trader.ledger.journal import load, save
from fx_trader.ledger.records import Decision, ModeChange, Prediction, Trade
from fx_trader.ledger.records import Fill as LedgerFill
from fx_trader.ledger.records import Order as LedgerOrder
from fx_trader.models import MINUTE_MS
from fx_trader.modes.gate import guarded_submit
from fx_trader.modes.state import make_reason
from fx_trader.predict.series import Series
from fx_trader.runtime import app
from fx_trader.runtime.accounts import StrategyView, load_accounts_config
from fx_trader.runtime.runtime import Runtime
from fx_trader.status.store import StatusStore
from fx_trader.storage import Store
from fx_trader.strategies.external import GeneratedStrategy, build_strategies
from fx_trader.trading.records import OrderRequest

DAYS = 3
ACCOUNTS = """
[[account]]
id = "main"
initial_cash = 100000

[[account]]
id = "random-01"
policy = "external"
strategy = "random"
seed = 11
initial_cash = 50000
[account.strategy_settings]
random_rate = 0.5

[[account]]
id = "trend-01"
policy = "external"
strategy = "momentum"
initial_cash = 50000
[account.strategy_settings]
momentum_min = 60
"""
GENERATED = ("random-01", "trend-01")


class Wave(Market):
    """周期のある合成の価格。向きが変わるので、買いと売りの両方が出る"""

    def __init__(self, period_min=180, amplitude=0.4, drift=0.0):
        super().__init__()
        self.period_min = period_min
        self.amplitude = amplitude
        self.drift = drift

    def mid(self, ts_ms):
        minutes = (ts_ms - START) / MINUTE_MS
        wave = self.amplitude * math.sin(2 * math.pi * minutes / self.period_min)
        return round(150.0 + wave + self.drift * minutes, 4)


def series_of(market, hours=4):
    # 予測の時刻より前に始まった、直近の1分足を、価格の式から作る
    def provide(view: StrategyView) -> Series:
        ts = view.ts_ms - np.arange(hours * 60, 0, -1, dtype=np.int64) * MINUTE_MS
        mid = np.array([market.mid(int(item)) for item in ts])
        spread = np.full(len(ts), 0.003)
        return Series(ts, mid, mid + 0.001, mid - 0.001, mid, spread)

    return provide


@pytest.fixture
def accounts_file(tmp_path):
    path = tmp_path / "accounts.toml"
    path.write_text(ACCOUNTS, encoding="utf-8")
    return path


def make(tmp_path, name, specs, market, predict=None, **modes):
    ledger = Store(tmp_path / f"{name}.sqlite3")
    status = StatusStore(tmp_path / f"{name}-status.sqlite3")
    runtime = Runtime(
        ledger,
        status,
        config(**modes),
        [target()],
        providers(market, predict),
        accounts=list(specs),
        strategies=build_strategies(specs, series_of(market)),
    )
    return runtime, ledger, status


def approve(ledger, account_ids):
    at = START - HOUR_MS
    for account_id in account_ids:
        save(
            ledger,
            [
                ModeChange(at, "all", "practice", make_reason("approve"), account_id),
                ModeChange(at, SYMBOL, "practice", make_reason("approve"), account_id),
            ],
        )


def play(runtime, days=DAYS):
    runtime.start(START)
    return run(runtime, START, START + days * 24 * HOUR_MS, 2 * MINUTE_MS)


def test_three_accounts_run_for_days_with_separate_records_and_pnl(tmp_path, accounts_file):
    specs = load_accounts_config(accounts_file)
    runtime, ledger, status = make(tmp_path, "run", specs, Wave())
    with ledger, status:
        play(runtime)
        assert runtime.account_ids == ("main", *GENERATED)
        trades = load(ledger, Trade)
        by_id = {name: by_account(trades, name) for name in runtime.account_ids}
        assert all(len(items) >= 10 for items in by_id.values())
        assert len(trades) == sum(len(items) for items in by_id.values())
        # 取引、約定、注文、判定、予測のどれにも、3つの識別子が付いて分かれる
        for kind in (Trade, LedgerFill, LedgerOrder, Decision, Prediction):
            assert {item.account_id for item in load(ledger, kind)} == set(runtime.account_ids)
        # 予測の版は、mainは採用した版、戦略の口座は戦略の名前
        versions = {
            name: {item.version for item in by_account(load(ledger, Prediction), name)}
            for name in runtime.account_ids
        }
        assert versions == {
            "main": {target().version},
            "random-01": {"random"},
            "trend-01": {"momentum"},
        }
        # 損益も口座ごとで、同じ値にならない
        totals = {name: trade_metrics(items)["total"] for name, items in by_id.items()}
        assert len({round(value, 6) for value in totals.values()}) == 3
        # 乱数売買は、買いも売りも建てる
        assert {item.side for item in by_id["random-01"]} == {"buy", "sell"}
        # 口座の残高は、口座の資金から、その口座の損益だけ動く(建玉が残っていれば、含み損益の分の差)
        for name, initial in (("main", 100_000.0), ("random-01", 50_000.0), ("trend-01", 50_000.0)):
            slot = runtime.slots[name]
            realized = sum(item.pnl for item in by_id[name])
            held = len(slot.account.list_positions())
            tolerance = 1.0 if held == 0 else 0.05 * initial
            assert slot.account.get_balance().cash == pytest.approx(
                initial + realized, abs=tolerance
            )
        # 実口座の記録はない
        for kind in (Trade, LedgerFill, LedgerOrder, Decision):
            assert {item.account for item in load(ledger, kind)} == {"virtual"}


def test_random_account_is_reproducible_from_its_seed(tmp_path, accounts_file):
    specs = load_accounts_config(accounts_file)
    found = []
    for name in ("first", "second"):
        runtime, ledger, status = make(tmp_path, name, specs, Wave())
        with ledger, status:
            play(runtime, days=1)
            found.append(
                [
                    (item.ts_ms, item.direction)
                    for item in by_account(load(ledger, Prediction), "random-01")
                ]
            )
    assert found[0] == found[1] and len(found[0]) > 20
    # 種を変えると、別の列になる
    other = load_accounts_config(accounts_file)
    changed = tuple(
        item if item.account_id != "random-01" else type(item)(
            item.account_id, item.initial_cash, item.policy, item.versions, item.risk,
            item.strategy, 12, item.strategy_settings,
        )
        for item in other
    )  # fmt: skip
    runtime, ledger, status = make(tmp_path, "third", changed, Wave())
    with ledger, status:
        play(runtime, days=1)
        third = [
            (item.ts_ms, item.direction)
            for item in by_account(load(ledger, Prediction), "random-01")
        ]
    assert third != found[0]


def test_generated_accounts_never_reach_the_real_account_through_the_config(
    tmp_path, accounts_file
):
    specs = load_accounts_config(accounts_file)
    runtime, ledger, status = make(tmp_path, "safe", specs, Wave())
    with ledger, status:
        # 全体と銘柄が実践に承認されていても、戦略の口座は実口座の注文を送れない
        approve(ledger, runtime.account_ids)
        play(runtime, days=1)
        request = OrderRequest("c-real", SYMBOL, 1, 150.0, 1.0, START)
        for name in GENERATED:
            slot = runtime.slots[name]
            assert slot.policy == "external"
            assert slot.manager.can_trade_real(SYMBOL) is False
            assert slot.manager.may_enter("real", SYMBOL) is False
            result = guarded_submit(slot.manager, slot.trader, request, 149.0, "real")
            assert (result.order, result.reason) == (None, "account")
            # 識別子を指定しても、mainのモードの管理でも拒否する
            result = guarded_submit(
                runtime.slots["main"].manager, slot.trader, request, 149.0, "real", name
            )
            assert (result.order, result.reason) == (None, "account")
        # 運転の間に、仮想でない記録は1件も作られていない
        for kind in (Trade, LedgerFill, LedgerOrder, Decision):
            records = load(ledger, kind)
            assert records and {item.account for item in records} == {"virtual"}
        assert by_account(load(ledger, Trade), "random-01")


def records_of(ledger, account_id):
    loaded = {}
    for kind in (Prediction, Decision, LedgerOrder, LedgerFill, Trade, ModeChange):
        loaded[kind.__name__] = [
            asdict(item) for item in by_account(load(ledger, kind), account_id)
        ]
    return loaded


def test_generated_accounts_do_not_change_the_main_account_decisions_or_modes(tmp_path):
    # 下がる価格では、売る予測のmainは勝ち、乱数売買と順張りの口座は負けて、モードが止まる
    specs = load_accounts_config_text(tmp_path, ACCOUNTS)
    alone = specs[:1]
    market = Wave(period_min=360, amplitude=0.1, drift=-0.004)
    with_others, ledger_a, status_a = make(
        tmp_path, "with", specs, market, predictor(-1), s2_window=3
    )
    only_main, ledger_b, status_b = make(
        tmp_path, "alone", alone, market, predictor(-1), s2_window=3
    )
    with ledger_a, status_a, ledger_b, status_b:
        for ledger, ids in ((ledger_a, ("main", *GENERATED)), (ledger_b, ("main",))):
            approve(ledger, ids)
        play(with_others)
        play(only_main)
        main_a, main_b = records_of(ledger_a, "main"), records_of(ledger_b, "main")
        assert len(main_a["Trade"]) > 10
        # 口座ごとのモードなので、戦略の口座があっても、mainの記録は完全に同じ
        assert main_a == main_b
        # 戦略の口座には、損失のモード停止があり、mainの状態には入らない
        stops = [
            item
            for item in load(ledger_a, ModeChange)
            if item.reason.startswith("stop:") and item.account_id != "main"
        ]
        assert stops and {item.account_id for item in stops} <= set(GENERATED)
        assert not [item for item in main_a["ModeChange"] if item["reason"].startswith("stop:")]
        # mainのモードも、戦略の口座がない時と同じ
        for scope in ("all", SYMBOL):
            assert with_others.slots["main"].manager.mode(scope) == only_main.slots[
                "main"
            ].manager.mode(scope)
        # 戦略の口座のモード停止は、その口座の状態だけを変える
        assert any(
            with_others.slots[name].manager.mode(SYMBOL) == "evaluation" for name in GENERATED
        )


def load_accounts_config_text(tmp_path, text):
    path = tmp_path / "accounts-inline.toml"
    path.write_text(text, encoding="utf-8")
    return load_accounts_config(path)


def run_app(tmp_path, monkeypatch, specs, inside=None, **extra):
    seen = {}

    def fake_loop(runtime, *args, **kwargs):
        seen["runtime"] = runtime
        if inside:
            inside(runtime)

    monkeypatch.setattr(app, "targets_from_versions", lambda root, versions: [target()])
    monkeypatch.setattr(app, "run_loop", fake_loop)
    cfg = config()
    code = app.run_virtual(
        db_path=tmp_path / "app.sqlite3",
        status_path=tmp_path / "app-status.sqlite3",
        models_root=tmp_path / "models",
        versions=["v"],
        clock=lambda: START,
        sleep=lambda seconds: None,
        predict_config=cfg.predict,
        modes_config=cfg.modes,
        fx_holidays=cfg.fx_holidays,
        accounts=specs,
        **extra,
    )
    assert code == 0
    return seen["runtime"]


def test_run_virtual_builds_the_strategies_from_the_config(tmp_path, monkeypatch, accounts_file):
    specs = load_accounts_config(accounts_file)

    def inside(runtime):
        assert runtime.account_ids == ("main", *GENERATED)
        random, trend = runtime.slots["random-01"].strategy, runtime.slots["trend-01"].strategy
        assert isinstance(random, GeneratedStrategy) and isinstance(trend, GeneratedStrategy)
        assert (random.name, random.seed, random.settings.random_rate) == ("random", 11, 0.5)
        assert (trend.name, trend.settings.momentum_min) == ("momentum", 60)
        assert runtime.slots["main"].strategy is None
        # 保存した足を読む(足がなければ建てない)
        view = StrategyView("random-01", SYMBOL, "gmo_fx", 15, START, 150.0, 150.003)
        assert len(random.series_of(view).ts_ms) == 0 and random.entry_direction(view) == 0

    run_app(tmp_path, monkeypatch, specs, inside)


def test_a_strategy_passed_by_the_caller_wins_over_the_config(tmp_path, monkeypatch, accounts_file):
    class Mine:
        name = "mine"

        def entry_direction(self, view):
            return 1

    mine = Mine()
    runtime = run_app(
        tmp_path, monkeypatch, load_accounts_config(accounts_file), strategies={"random-01": mine}
    )
    assert runtime.slots["random-01"].strategy is mine
    assert isinstance(runtime.slots["trend-01"].strategy, GeneratedStrategy)
