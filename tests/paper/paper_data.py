# {
#   "責務": {"paper_data": "仮想取引のテストで使う、合成の価格、合図、設定を作る"}
# }
from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import numpy as np

from fx_trader.models import MINUTE_MS, to_ms
from fx_trader.paper.account import AccountSpec, BarRow, PaperAccount
from fx_trader.paper.store import AccountState
from fx_trader.predict.config import load_predict_config
from fx_trader.predict.models import Prediction
from fx_trader.predict.registry import LiveSignal
from fx_trader.predict.series import Series

REAL_CONFIG = Path(__file__).resolve().parents[2] / "config" / "predict.toml"
DAY_MS = 86_400_000
HOUR_MS = 3_600_000
# 2026-03-04(水)の日本時間7時。取引日の始まり
T0 = to_ms(datetime(2026, 3, 3, 22, tzinfo=UTC))
BUDGET = Decimal("100000")


# {
#   "責務": {"make_config": "実際の予測の設定の、組み合わせの項目を置き換える"},
#   "処理": ["読んで置き換える"],
#   "引数": {"changes": "置き換える項目"},
#   "戻り値": {"value": "設定"}
# }
def make_config(**changes):
    base = load_predict_config(REAL_CONFIG)
    return replace(base, portfolio=replace(base.portfolio, **changes))


# {
#   "責務": {"at": "取引日の番号と日本時間の時刻から、UTCのミリ秒を求める"},
#   "処理": ["取引日の始まり(日本時間7時)からの差を足す"],
#   "引数": {"day": "T0からの日の番号", "hour": "日本時間の時", "minute": "分"},
#   "戻り値": {"ts_ms": "UTCのミリ秒"}
# }
def at(day, hour, minute=0):
    return T0 + day * DAY_MS + (hour - 7) * HOUR_MS + minute * MINUTE_MS


# {
#   "責務": {"walk_series": "乱歩の価格の1分足を作る"},
#   "処理": ["種から始値と値幅を作る", "指定の分を除いて欠けにする"],
#   "引数": {
#     "start_ms": "最初の足の開始", "count": "分の数", "seed": "乱数の種",
#     "price": "最初の価格", "step": "1分の値動きの大きさ", "spread": "スプレッド",
#     "missing": "欠けにする分の位置"
#   },
#   "戻り値": {"series": "1分足"}
# }
def walk_series(start_ms, count, seed=0, price=100.0, step=0.05, spread=0.01, missing=()):
    random = np.random.default_rng(seed)
    close = price + np.cumsum(random.normal(0.0, step, count))
    opening = np.concatenate([[price], close[:-1]])
    high = np.maximum(opening, close) + random.uniform(0.0, step, count)
    low = np.minimum(opening, close) - random.uniform(0.0, step, count)
    keep = np.ones(count, dtype=bool)
    keep[list(missing)] = False
    ts = start_ms + np.arange(count, dtype=np.int64) * MINUTE_MS
    values = (opening, high, low, close, np.full(count, spread))
    return Series(ts[keep], *(value[keep] for value in values))


# {
#   "責務": {"flat_series": "平らな価格の1分足を作り、指定の分だけ値を変える"},
#   "処理": ["同じ価格の足を作る", "指定の分から後の価格に段差を足す"],
#   "引数": {
#     "start_ms": "最初の足の開始", "count": "分の数", "price": "価格",
#     "moves": "足の開始の時刻と段差の対応", "spread": "スプレッド"
#   },
#   "戻り値": {"series": "高値と安値が始値と同じ1分足"}
# }
def flat_series(start_ms, count, price=100.0, moves=None, spread=0.01):
    steps = np.zeros(count)
    for ts_ms, delta in (moves or {}).items():
        steps[(ts_ms - start_ms) // MINUTE_MS] += delta
    mid = price + np.cumsum(steps)
    ts = start_ms + np.arange(count, dtype=np.int64) * MINUTE_MS
    return Series(ts, mid.copy(), mid.copy(), mid.copy(), mid.copy(), np.full(count, spread))


# {
#   "責務": {"bar_at": "系列の1本を、口座に渡す足にする"},
#   "処理": ["位置の値を取り出す"],
#   "引数": {"series": "1分足", "position": "足の位置"},
#   "戻り値": {"value": "足"}
# }
def bar_at(series, position):
    names = ("open", "high", "low", "close", "spread")
    values = (float(getattr(series, name)[position]) for name in names)
    return BarRow(int(series.ts_ms[position]), *values)


# {
#   "責務": {"signal": "合図の足の値を持つ、1件の合図を作る"},
#   "処理": ["向きの付いた期待値の合図にする"],
#   "引数": {
#     "pred_ms": "予測の時刻", "direction": "向き", "symbol": "銘柄", "price": "合図の足の終値",
#     "changes": "置き換える項目"
#   },
#   "戻り値": {"signal": "合図"}
# }
def signal(pred_ms, direction=1, symbol="USD_JPY", price=100.0, **changes):
    values = {
        "version": f"{symbol}-v",
        "source": "gmo_fx",
        "symbol": symbol,
        "horizon_min": 15,
        "pred_ms": pred_ms,
        "direction": direction,
        "ev": float(direction),
        "cost": 0.02,
        "stop_width": 0.5,
        "atr": 0.25,
        "prediction": Prediction(pred_ms, direction, 0.6, 0.0, -1.0, 1.0, 0.5),
        "price": price,
        "spread": 0.01,
        "base_symbol": symbol,
    }
    return LiveSignal(**(values | changes))


# {
#   "責務": {"FixedRates": "固定の円の値を返す"},
#   "フィールド": {"rates": "通貨ごとの円の値"}
# }
class FixedRates:
    # {
    #   "責務": {"__init__": "円の値の対応を持つ"},
    #   "処理": ["対応を残す"],
    #   "引数": {"rates": "通貨ごとの円の値"},
    #   "戻り値": []
    # }
    def __init__(self, rates=None):
        self.rates = rates or {}

    # {
    #   "責務": {"at": "通貨の円の値を返す"},
    #   "処理": ["円は1、他は対応の値"],
    #   "引数": {
    #     "currency": "通貨", "ts_ms": "時刻", "venue": "取引先",
    #     "max_age_ms": "使う気配の古さの上限。未指定なら無制限"
    #   },
    #   "戻り値": {"value": "円の値かNone"}
    # }
    def at(self, currency, ts_ms, venue, *, max_age_ms=None):
        return 1.0 if currency == "JPY" else self.rates.get(currency)


# {
#   "責務": {"make_account": "空の状態の口座を作る"},
#   "処理": ["条件と空の状態で作る"],
#   "引数": {
#     "name": "名前",
#     "config": "設定",
#     "budget": "予算",
#     "leverage": "レバレッジ",
#     "symbols": "対象の銘柄"
#   },
#   "戻り値": {"value": "口座"}
# }
def make_account(name="judge", config=None, budget=BUDGET, leverage=None, symbols=None):
    spec = AccountSpec(name, budget, leverage or {}, symbols)
    return PaperAccount(spec, config or make_config(), AccountState())


# {
#   "責務": {"table": "指定の表の行の値を取り出す"},
#   "処理": ["表の名前で選ぶ"],
#   "引数": {"rows": "行", "name": "名前"},
#   "戻り値": {"value": "値の一覧"}
# }
def table(rows, name):
    return [row.values for row in rows if row.table == name]


# {
#   "責務": {"events": "注文の状態の行を、状態と理由の組にする"},
#   "処理": ["order_eventsの行を取り出す"],
#   "引数": {"rows": "行"},
#   "戻り値": {"events": "(状態, 理由)の一覧"}
# }
def events(rows):
    return [(row["status"], row.get("reason")) for row in table(rows, "order_events")]
