from dataclasses import replace

import pytest
from runtime_data import (
    SPREAD,
    START,
    Market,
    config,
    predictor,
    providers,
    run,
    target,
)

from fx_trader.models import MINUTE_MS, Quote
from fx_trader.runtime.runtime import Runtime
from fx_trader.status.store import StatusStore
from fx_trader.storage import Store

OLD = ("USD_JPY", "GBP_JPY", "AUD_JPY")
NEW = "EUR_JPY"


@pytest.fixture
def ledger(tmp_path):
    with Store(tmp_path / "fx.sqlite3") as opened:
        yield opened


@pytest.fixture
def status(tmp_path):
    with StatusStore(tmp_path / "status.sqlite3") as opened:
        yield opened


# {
#   "責務": {"WindowMarket": "銘柄ごとに、気配を配る期間を区切る取得元"},
#   "フィールド": {"first": "銘柄ごとの最初の気配の時刻", "last": "銘柄ごとの最後の気配の時刻"}
# }
class WindowMarket(Market):
    # {
    #   "責務": {"__init__": "銘柄ごとの期間を持つ"},
    #   "引数": {"first": "最初の時刻の表", "last": "最後の時刻の表"},
    #   "戻り値": []
    # }
    def __init__(self, first: dict[str, int], last: dict[str, int]) -> None:
        super().__init__()
        self.first = first
        self.last = last

    # {
    #   "責務": {"fetch": "期間の中で、銘柄に許された時刻の気配だけを返す"},
    #   "引数": {
    #     "source": "取得元", "symbol": "銘柄", "start_ms": "開始", "end_ms": "終了(含まない)"
    #   },
    #   "戻り値": {"quotes": "気配の一覧"}
    # }
    def fetch(self, source: str, symbol: str, start_ms: int, end_ms: int) -> list[Quote]:
        quotes = super().fetch(source, symbol, start_ms, end_ms)
        low = self.first.get(symbol, START)
        high = self.last.get(symbol, START + 10**12)
        return [quote for quote in quotes if low <= quote.ts_ms <= high]


# {
#   "責務": {"test_pending_entry_margin_counts_against_the_budget": "待ちの証拠金を数える"},
#   "処理": [
#     "旧銘柄3つは判断の時刻の気配だけがあり、注文が約定せず待ちのまま残す",
#     "新銘柄は15分後から気配があり、その時刻に建てる(建てるかどうかは残りの枠で決まる)",
#     "待ちの注文と建玉の証拠金の合計が、グループの上限を超えないことを確かめる"
#   ],
#   "引数": {"ledger": "記録", "status": "画面の状態"},
#   "戻り値": []
# }
def test_pending_entry_margin_counts_against_the_budget(ledger, status):
    market = WindowMarket(
        first={NEW: START + 15 * MINUTE_MS},
        last={symbol: START for symbol in OLD},
    )
    base = predictor(1, 0.15, 0.7, 1.0)

    def predict(item, now_ms):
        prediction = base(item, now_ms)
        if item.symbol == NEW and now_ms < START + 15 * MINUTE_MS:
            return replace(prediction, direction=0, entry=0)
        return prediction

    targets = [target(symbol) for symbol in (*OLD, NEW)]
    runtime = Runtime(ledger, status, config(), targets, providers(market, predict))
    runtime.start(START)
    run(runtime, START, START + 30 * MINUTE_MS)

    pending = [
        order
        for order in runtime.account.list_orders()
        if order.purpose == "entry" and order.state.value == "accepted"
    ]
    positions = runtime.account.list_positions()
    # 前提の確認: 旧銘柄の注文は約定せず待ちのまま残っている
    assert pending and {order.symbol for order in pending} <= set(OLD)
    assert {position.symbol for position in positions} <= {NEW}

    pending_margin = sum(
        order.units * (market.mid(START) + SPREAD / 2) / order.leverage for order in pending
    )
    used = sum(position.margin for position in positions) + pending_margin
    risk = config().risk
    # 4銘柄は1つのグループなので、待ちの注文の証拠金も含めてグループの上限を超えないことを確かめる
    assert used <= risk.budget_yen * risk.group_share * 1.01, (used, risk.budget_yen)
