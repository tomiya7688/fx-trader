# {
#   "責務": {"ledger_data": "記録と分析のテストで使う、手計算できる記録を作る"},
#   "補足": ["値は2進数で正確に表せる数にして、浮動小数点の誤差を避けます"]
# }
from datetime import UTC, datetime

from fx_trader.ledger.records import (
    Fill,
    ModeChange,
    Order,
    Prediction,
    Trade,
    judge_outcome,
)
from fx_trader.models import to_ms

# 日本時間2026-11-30(月)10時。取引日は2026-11-30
T0 = to_ms(datetime(2026, 11, 30, 1, 0, tzinfo=UTC))
HOUR_MS = 3_600_000
DAY_MS = 24 * HOUR_MS
SPREAD = 0.0625


# {
#   "責務": {"prediction": "予測を作る。指定がない値は上がるという予測にする"},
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
        "spread": SPREAD,
    }
    values.update(changes)
    return Prediction(**values)


# {
#   "責務": {"judged_set": "手計算した5件の予測と結果の組を返す"},
#   "処理": ["5件の予測を作り、実際の変化で結果を作る"],
#   "引数": {"symbol": "銘柄", "start_ms": "最初の予測の時刻", "step_ms": "予測の間隔"},
#   "戻り値": {"records": "(予測, 結果)の一覧"}
# }
def judged_set(symbol="USD_JPY", start_ms=T0, step_ms=HOUR_MS):
    # (向き, 上がる見込み, 予想値幅, 範囲の下側, 範囲の上側, 実際の変化)
    cases = [
        (1, 0.75, 0.25, -0.125, 0.5, 0.5),
        (1, 0.6, 0.25, -0.125, 0.5, -0.25),
        (-1, 0.25, -0.5, -1.0, 0.0, -0.5),
        (1, 0.6, 0.25, -0.125, 0.5, 0.0625),
        (0, 0.5, 0.0, -0.5, 0.5, 0.5),
    ]
    pairs = []
    for number, (direction, prob_up, expected, low, high, actual) in enumerate(cases):
        ts_ms = start_ms + number * step_ms
        made = prediction(
            symbol=symbol,
            ts_ms=ts_ms,
            direction=direction,
            prob_up=prob_up,
            expected_change=expected,
            range_low=low,
            range_high=high,
        )
        pairs.append((made, judge_outcome(made, 150.0 + actual, ts_ms + 15 * 60_000)))
    return pairs


# {
#   "責務": {"trade": "取引を作る。指定がない値は仮想口座の1銘柄の取引にする"},
#   "処理": ["既定の値に指定の値を重ねて作る"],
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
        "qty": 10_000.0,
        "leverage": 10.0,
        "entry_ms": T0,
        "exit_ms": T0 + HOUR_MS,
        "entry_price": 150.0,
        "exit_price": 150.5,
        "cost": 50.0,
        "pnl": 300.0,
        "exit_reason": "take_profit",
        "prediction_key": None,
        "expected_pnl": 250.0,
    }
    values.update(changes)
    return Trade(**values)


# {
#   "責務": {"virtual_trades": "手計算した仮想口座の4件の取引を返す"},
#   "処理": ["3つの取引日に、損益が+300、-100、+200、-300の取引を置く"],
#   "引数": {},
#   "戻り値": {"trades": "取引の一覧"}
# }
def virtual_trades():
    pnls = [(0, 300.0), (1, -100.0), (DAY_MS, 200.0), (2 * DAY_MS, -300.0)]
    return [
        trade(trade_id=f"v{number}", exit_ms=T0 + offset + number + 1, pnl=pnl)
        for number, (offset, pnl) in enumerate(pnls)
    ]


# {
#   "責務": {"order": "注文の記録を作る"},
#   "処理": ["既定の値に指定の値を重ねて作る"],
#   "引数": {"changes": "上書きする項目"},
#   "戻り値": {"order": "注文"}
# }
def order(**changes):
    values = {
        "order_id": "o1",
        "account": "real",
        "symbol": "USD_JPY",
        "asset": "fx",
        "side": "buy",
        "qty": 1000.0,
        "leverage": 10.0,
        "kind": "entry",
        "state": "unsent",
        "ts_ms": T0,
        "price": None,
        "prediction_key": None,
    }
    values.update(changes)
    return Order(**values)


# {
#   "責務": {"fill": "約定の記録を作る"},
#   "処理": ["既定の値に指定の値を重ねて作る"],
#   "引数": {"changes": "上書きする項目"},
#   "戻り値": {"fill": "約定"}
# }
def fill(**changes):
    values = {
        "fill_id": "f1",
        "order_id": "o1",
        "account": "real",
        "symbol": "USD_JPY",
        "side": "buy",
        "qty": 1000.0,
        "price": 150.25,
        "fee": 0.0,
        "ts_ms": T0 + 1000,
        "broker_fill_id": "b1",
    }
    values.update(changes)
    return Fill(**values)


# {
#   "責務": {"mode_change": "モードの変更の記録を作る"},
#   "処理": ["既定の値に指定の値を重ねて作る"],
#   "引数": {"changes": "上書きする項目"},
#   "戻り値": {"change": "モードの変更"}
# }
def mode_change(**changes):
    values = {"ts_ms": T0, "scope": "all", "mode": "evaluation", "reason": "開始"}
    values.update(changes)
    return ModeChange(**values)
