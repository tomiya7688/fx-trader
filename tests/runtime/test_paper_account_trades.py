from decimal import Decimal

import pytest
from runtime_data import SYMBOL, Market, config, providers, target

from fx_trader.paper.account import CANDIDATE, JUDGE, RESEARCH, symbol_account
from fx_trader.paper.store import PaperStore, Row
from fx_trader.runtime.paper_account_trades import PaperTradesError, load_paper_trades
from fx_trader.runtime.runtime import Runtime
from fx_trader.status.store import StatusStore
from fx_trader.storage import Store

SOURCE = "gmo_fx"
ENTRY_MS = 1_000_000_000
MINE = JUDGE


# {
#   "責務": {"rows": "仮想取引1件ぶんの、建ての注文と取引の行を作る"},
#   "処理": ["horizonがNoneなら建ての注文の行を作らない"],
#   "引数": {
#     "account": "paperの口座", "version": "版", "pred_ms": "予測の時刻", "source": "取引先",
#     "horizon": "時間幅"
#   },
#   "戻り値": {"rows": "行の一覧"}
# }
def rows(account=MINE, version="v1", pred_ms=ENTRY_MS, source=SOURCE, horizon=15):
    key = {"account": account, "version": version, "pred_ms": pred_ms}
    common = {**key, "source": source, "symbol": SYMBOL, "direction": 1}
    trade = Row(
        "trades",
        {
            **common,
            "quantity": Decimal(1000),
            "entry_ms": pred_ms + 60_000,
            "exit_ms": pred_ms + 120_000,
            "entry_price": Decimal("150"),
            "exit_price": Decimal("150.1"),
            "fee_yen": Decimal("3"),
            "pnl_yen": Decimal("97"),
            "reason": "horizon",
            "exit_day": 0,
        },
    )
    if horizon is None:
        return [trade]
    order = Row("orders", {**common, "kind": "open", "type": "market", "horizon_min": horizon})
    return [order, trade]


# {
#   "責務": {"write": "一時フォルダの仮想取引の記録に行を書く"},
#   "引数": {"path": "記録の場所", "items": "行の一覧"},
#   "戻り値": {"path": "記録の場所"}
# }
def write(path, items):
    with PaperStore(path) as store:
        store.append(store.start_run(0, "test", {}), items)
    return path


def test_loads_only_the_judge_account_of_the_source_as_virtual_trades(tmp_path):
    path = write(
        tmp_path / "paper.sqlite",
        rows()
        + rows(account=RESEARCH)
        + rows(account=CANDIDATE)
        + rows(account=symbol_account(SOURCE, SYMBOL))
        + rows(pred_ms=ENTRY_MS + 60_000, source="bitflyer"),
    )
    found = load_paper_trades(path, SOURCE, [SYMBOL])
    assert len(found) == 1
    item = found[0]
    assert (item.account, item.account_id, item.symbol) == ("virtual", "paper", SYMBOL)
    assert (item.pnl, item.cost, item.side, item.asset) == (97.0, 3.0, "buy", "fx")
    assert item.prediction_key == f"{ENTRY_MS}|{SYMBOL}|15|v1"


def test_a_trade_without_a_known_version_has_no_prediction_key(tmp_path):
    path = write(
        tmp_path / "paper.sqlite",
        rows(horizon=None)
        + rows(version="", pred_ms=ENTRY_MS + 60_000)
        + rows(version="v1|x", pred_ms=ENTRY_MS + 120_000),
    )
    assert [item.prediction_key for item in load_paper_trades(path, SOURCE, [SYMBOL])] == [None] * 3


def test_missing_and_broken_records_are_errors_and_are_not_created(tmp_path):
    missing = tmp_path / "none.sqlite"
    broken = tmp_path / "broken.sqlite"
    broken.write_bytes(b"not a database" * 100)
    for path in (missing, broken):
        with pytest.raises(PaperTradesError):
            load_paper_trades(path, SOURCE, [SYMBOL])
    assert not missing.exists()


def test_a_broken_value_is_an_error(tmp_path):
    path = write(tmp_path / "paper.sqlite", rows())
    with PaperStore(path) as store, store._db:
        store._db.execute("UPDATE trades SET pnl_yen='x'")
    with pytest.raises(PaperTradesError):
        load_paper_trades(path, SOURCE, [SYMBOL])


@pytest.fixture
def ledger(tmp_path):
    with Store(tmp_path / "fx.sqlite3") as opened:
        yield opened


@pytest.fixture
def status(tmp_path):
    with StatusStore(tmp_path / "status.sqlite3") as opened:
        yield opened


def make(ledger, status, **kwargs):
    return Runtime(ledger, status, config(), [target()], providers(Market()), **kwargs)


def test_runtime_passes_the_paper_account_only_to_the_promotion_data(ledger, status, tmp_path):
    path = write(tmp_path / "paper.sqlite", rows())
    runtime = make(ledger, status, paper_db=path)
    slot = runtime.slots["main"]
    data = runtime._promotion_data(slot)
    assert [item.account_id for item in data.paper_trades] == ["paper"]
    assert list(data.trades) == []
    assert runtime._mode_data(slot).paper_trades is None


def test_runtime_treats_no_or_missing_paper_records_as_missing(ledger, status, tmp_path):
    for kwargs in ({}, {"paper_db": tmp_path / "none.sqlite"}):
        runtime = make(ledger, status, **kwargs)
        assert runtime._promotion_data(runtime.slots["main"]).paper_trades is None
