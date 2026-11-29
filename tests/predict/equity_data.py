# {
#   "責務": {"equity_data": "株式の予測の流れのテストに使う、昼休みのある合成の価格を作る"}
# }
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import numpy as np

from fx_trader.config import load_config
from fx_trader.equities import build_exchanges
from fx_trader.models import MINUTE_MS, Bar, to_ms
from fx_trader.predict.config import load_predict_config
from fx_trader.storage import Store

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "config" / "default.toml"
PREDICT_CONFIG = ROOT / "config" / "predict.toml"
# 10月1日(木)の0時(UTC)から、11月7日(土)の0時までの合成の価格。米国の夏時間は11月1日に終わる
START_MS = to_ms(datetime(2026, 10, 1, tzinfo=UTC))
END_MS = to_ms(datetime(2026, 11, 7, tzinfo=UTC))
# 現在の時刻は、最後の足の翌日
NOW_MS = END_MS + 1440 * MINUTE_MS
# 円に直す値(USD/JPY)の中心
USD_JPY = 150.0


# {
#   "責務": {"data_config": "データ側の設定(取引所と品質の基準)を読む"},
#   "処理": ["既定の設定ファイルを読む"],
#   "引数": {},
#   "戻り値": {"config": "設定"}
# }
def data_config():
    return load_config(DEFAULT_CONFIG)


# {
#   "責務": {"exchanges": "日本と米国の取引所を返す"},
#   "処理": ["設定から作る"],
#   "引数": {},
#   "戻り値": {"exchanges": "取引所の表"}
# }
def exchanges():
    return build_exchanges(data_config())


# {
#   "責務": {"equity_config": "短い期間で学習できる、株式の予測の設定を作る"},
#   "処理": ["実際の設定を読み、yahooの日数と特徴の群を小さくする"],
#   "引数": {"periods": "yahooの日数の表。省略すると6、2、3、6日", "changes": "置き換える項目"},
#   "戻り値": {"config": "設定"}
# }
def equity_config(periods=None, **changes):
    from dataclasses import replace

    table = periods or {
        "train_days": 6,
        "calibrate_days": 2,
        "test_days": 3,
        "holdout_days": 6,
    }
    values = {"periods": {"yahoo": table}, "feature_groups": ()}
    return replace(load_predict_config(PREDICT_CONFIG), **(values | changes))


# {
#   "責務": {"equity_bars": "取引所が開いている分だけ、周期のある価格の足を作る"},
#   "処理": [
#     "期間の分のうち、取引所が開いている分を選ぶ",
#     "4時間の周期の波と小さな揺れを、開いている分の順番で価格にする"
#   ],
#   "引数": {
#     "symbol": "銘柄", "exchange": "取引所", "base": "中心の価格", "seed": "乱数の種",
#     "start_ms": "開始", "end_ms": "終了(含まない)"
#   },
#   "戻り値": {"bars": "取得元yahooの約定の足の一覧"}
# }
def equity_bars(symbol, exchange, base, seed, start_ms=START_MS, end_ms=END_MS):
    minutes = np.arange(start_ms, end_ms, MINUTE_MS, dtype=np.int64)
    minutes = minutes[exchange.is_open(minutes)]
    count = np.arange(len(minutes))
    rng = np.random.default_rng(seed)
    wave = 0.004 * np.sin(2 * np.pi * count / 240 + seed)
    close = base * (1 + wave + rng.normal(0.0, 0.0004, len(minutes)))
    bars = []
    for start, value in zip(minutes.tolist(), close.tolist(), strict=True):
        price = Decimal(f"{value:.4f}")
        high = Decimal(f"{value * 1.0003:.4f}")
        low = Decimal(f"{value * 0.9997:.4f}")
        bars.append(Bar("yahoo", symbol, start, "trade", price, high, low, price, "broker"))
    return bars


# {
#   "責務": {"usd_jpy_bars": "円に直す値になる、gmo_fxのUSD/JPYの買値と売値の足を作る"},
#   "処理": ["全部の分に、中心150円の小さな揺れの中値から、買値と売値の足を作る"],
#   "引数": {"start_ms": "開始", "end_ms": "終了(含まない)"},
#   "戻り値": {"bars": "足の一覧"}
# }
def usd_jpy_bars(start_ms=START_MS, end_ms=END_MS):
    minutes = np.arange(start_ms, end_ms, MINUTE_MS, dtype=np.int64)
    mid = USD_JPY + np.random.default_rng(7).normal(0.0, 0.01, len(minutes))
    bars = []
    for start, value in zip(minutes.tolist(), mid.tolist(), strict=True):
        for side, shift in (("bid", -0.01), ("ask", 0.01)):
            price = Decimal(f"{value + shift:.4f}")
            bars.append(Bar("gmo_fx", "USD_JPY", start, side, price, price, price, price, "broker"))
    return bars


# {
#   "責務": {"make_equity_db": "米国株の安い銘柄と高い銘柄と、USD/JPYの足を持つ保存先を作る"},
#   "処理": ["SPY(約20ドル)、NVDA(約1500ドル)、USD/JPYの足を保存する"],
#   "引数": {"path": "SQLiteの場所", "start_ms": "開始"},
#   "戻り値": [],
#   "副作用": {"ファイル": "保存先を作る"}
# }
def make_equity_db(path, start_ms=START_MS):
    us = exchanges()["us"]
    with Store(path) as store:
        store.upsert_bars(equity_bars("SPY", us, 20.0, 1, start_ms))
        store.upsert_bars(equity_bars("NVDA", us, 1500.0, 2, start_ms))
        store.upsert_bars(usd_jpy_bars(start_ms))
