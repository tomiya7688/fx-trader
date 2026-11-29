# {
#   "責務": {"status_data": "状態の画面のテストで使う、手計算できる記録とスナップショットを作る"},
#   "補足": ["値は2進数で正確に表せる数にして、浮動小数点の誤差を避けます"]
# }
from datetime import UTC, datetime

from fx_trader.ledger.journal import save
from fx_trader.ledger.records import ModeChange, Prediction, Trade
from fx_trader.models import to_ms
from fx_trader.status.snapshot import (
    AccountSnapshot,
    AlertView,
    BalanceView,
    PositionView,
    ResumeProgress,
    Snapshot,
    SymbolSnapshot,
)
from fx_trader.status.store import StatusStore
from fx_trader.storage import Store

# 日本時間2026-11-30(月)10時。取引日は2026-11-30
T0 = to_ms(datetime(2026, 11, 30, 1, 0, tzinfo=UTC))
HOUR_MS = 3_600_000
DAY_MS = 24 * HOUR_MS
# 見本の現在時刻。日本時間10時5分
NOW = T0 + 5 * 60_000


# {
#   "責務": {"trade": "取引を作る。指定がない値は仮想口座のUSD_JPYの取引にする"},
#   "処理": ["既定の値に指定の値を重ねて作る。建てた時刻の指定がなければ、決済の30秒前にする"],
#   "引数": {"changes": "上書きする項目"},
#   "戻り値": {"trade": "取引"}
# }
def trade(**changes):
    values = {
        "trade_id": "t1",
        "account": "virtual",
        "asset": "fx",
        "symbol": "USD_JPY",
        "side": "buy",
        "qty": 1000.0,
        "leverage": 10.0,
        "entry_ms": None,
        "exit_ms": T0 + 60_000,
        "entry_price": 150.0,
        "exit_price": 151.5,
        "cost": 0.0,
        "pnl": 1500.0,
        "exit_reason": "take_profit",
        "prediction_key": None,
        "expected_pnl": None,
        "account_id": "main",
    }
    values.update(changes)
    if values["entry_ms"] is None:
        values["entry_ms"] = values["exit_ms"] - 30_000
    return Trade(**values)


# {
#   "責務": {"prediction": "予測を作る。指定がない値は、自信75%で上がるという予測にする"},
#   "処理": ["既定の値に指定の値を重ねて作る"],
#   "引数": {"changes": "上書きする項目"},
#   "戻り値": {"prediction": "予測"}
# }
def prediction(**changes):
    values = {
        "ts_ms": T0,
        "symbol": "USD_JPY",
        "horizon_min": 15,
        "version": "v1",
        "direction": 1,
        "prob_up": 0.75,
        "expected_change": 0.25,
        "range_low": -0.125,
        "range_high": 0.5,
        "size_confidence": 0.5,
        "mid": 150.0,
        "spread": 0.0625,
    }
    values.update(changes)
    return Prediction(**values)


# {
#   "責務": {"sample_snapshot": "仮想口座に2つの建玉がある見本のスナップショットを作る"},
#   "処理": ["実口座は使っていない状態にして、指定の値を重ねる"],
#   "引数": {"changes": "上書きする項目"},
#   "戻り値": {"snapshot": "スナップショット"}
# }
def sample_snapshot(**changes):
    virtual = AccountSnapshot(
        balance=BalanceView(
            cash=1_000_000.0, equity=1_012_500.0, margin_used=200_000.0, available=812_500.0
        ),
        positions=(
            PositionView("p1", "USD_JPY", 1, 1000.0, 2500.0, 149.5, T0 + HOUR_MS, 5000.0),
            PositionView("p2", "BTC_JPY", -1, 0.5, -500.0, None, None, None),
        ),
    )
    values = {
        "virtual": virtual,
        "real": None,
        "symbols": (
            SymbolSnapshot("USD_JPY", 150.25, NOW - 2000, ResumeProgress(3, 10, 40, 100)),
            SymbolSnapshot("BTC_JPY", 9_600_000.0, NOW - 30_000, None),
            SymbolSnapshot("EUR_JPY", None, None, None),
        ),
        "alerts": (AlertView(NOW - 60_000, "warning", "quote_gap", "EUR_JPYの価格が遅れています"),),
        "last_quote_ms": NOW - 2000,
        "needs_review": False,
        "evaluation_running": True,
    }
    values.update(changes)
    return Snapshot(**values)


# {
#   "責務": {"fill_ledger": "見本の記録を保存する"},
#   "処理": [
#     "全体は実践から評価に変わり、USD_JPYは実践にする",
#     "今日の仮想の取引2件(+1500、-500)と、前の取引日の取引1件(+9999)、予測1件を保存する"
#   ],
#   "引数": {"store": "記録の保存先"},
#   "戻り値": []
# }
def fill_ledger(store: Store) -> None:
    save(
        store,
        [
            ModeChange(T0 - DAY_MS, "all", "practice", "利用者の承認"),
            ModeChange(T0 - HOUR_MS, "all", "evaluation", "G1: 日の損失が上限に達した"),
            ModeChange(T0 - HOUR_MS, "USD_JPY", "practice", "利用者の承認"),
            trade(trade_id="t1", pnl=1500.0),
            trade(trade_id="t2", symbol="BTC_JPY", asset="crypto", pnl=-500.0),
            trade(trade_id="t0", exit_ms=T0 - DAY_MS, pnl=9999.0),
            prediction(),
        ],
    )


# {
#   "責務": {"open_stores": "記録の保存先と状態の保存先を、見本の入った状態で開く"},
#   "処理": ["記録に見本を保存する", "スナップショットがあれば公開する"],
#   "引数": {
#     "tmp_path": "一時フォルダ", "snapshot": "公開するスナップショット。Noneなら公開しない",
#     "updated_ms": "公開の時刻"
#   },
#   "戻り値": {"stores": "(記録, 状態)"}
# }
def open_stores(tmp_path, snapshot=None, updated_ms=NOW - 1000):
    ledger = Store(tmp_path / "ledger.sqlite3")
    fill_ledger(ledger)
    status = StatusStore(tmp_path / "status.sqlite3")
    if snapshot is not None:
        status.publish(snapshot, updated_ms)
    return ledger, status
