# {
#   "責務": {"paper_models": "仮想取引のテストで使う、小さな学習済みの版と試行の記録を作る"}
# }
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from decimal import Decimal

import numpy as np
from paper_data import T0, walk_series

from fx_trader.models import MINUTE_MS, Bar
from fx_trader.predict.features import build_features
from fx_trader.predict.labels import make_labels
from fx_trader.predict.models import DirectionModel, ModelBundle, MoveModel, RangeModel
from fx_trader.predict.registry import save_model
from fx_trader.predict.series import Series

HALF_SPREAD = 0.005
# 学習に使う足の分
_TRAIN_MINUTES = 3000
HORIZON_MIN = 15


# {
#   "責務": {"quote_bars": "中値の足から、保存する買値と売値の足を作る"},
#   "処理": ["半分の差を引いた足と足した足を作る"],
#   "引数": {"source": "取得元", "symbol": "銘柄", "series": "中値の足"},
#   "戻り値": {"bars": "足の一覧"}
# }
def quote_bars(source, symbol, series):
    bars = []
    for position, ts_ms in enumerate(series.ts_ms.tolist()):
        for price_type, shift in (("bid", -HALF_SPREAD), ("ask", HALF_SPREAD)):
            values = (
                Decimal(f"{getattr(series, name)[position] + shift:.5f}")
                for name in ("open", "high", "low", "close")
            )
            bars.append(Bar(source, symbol, ts_ms, price_type, *values, "quote"))
    return bars


# {
#   "責務": {"train_bundle": "合成の足で、軽い模型の組を学習する"},
#   "処理": ["特徴と正解を作り、ロジスティック回帰と値幅の回帰を学習する"],
#   "引数": {"cross": "特徴に一緒に使う銘柄の名前。Noneは使わない"},
#   "戻り値": ["模型の組", "学習に使った特徴"]
# }
def train_bundle(cross=None):
    series = walk_series(T0, _TRAIN_MINUTES, seed=11, price=150.0, step=0.05)
    others = {}
    if cross is not None:
        others[cross] = walk_series(T0, _TRAIN_MINUTES, seed=12, price=150.0, step=0.05)
    features = build_features(series, step_min=5, others=others, groups=())
    labels = make_labels(series, features.index, HORIZON_MIN)
    rows = np.flatnonzero(labels.valid)
    first, second = np.split(rows, [len(rows) * 7 // 10])
    direction = DirectionModel("logistic")
    direction.fit(
        features.matrix[first],
        labels.direction[first],
        features.matrix[second],
        labels.direction[second],
    )
    values = RangeModel()
    values.fit(features.matrix[first], labels.change[first])
    median = values.predict(features.matrix[second])[1]
    move = MoveModel("logistic")
    move.fit(features.matrix[first], labels.change[first])
    return ModelBundle(direction, values, labels.change[second], median, move), features


# {
#   "責務": {"model_meta": "指定の入力の銘柄の、版の情報を作る"},
#   "処理": ["15分の時間幅、5分の間隔の情報を作る"],
#   "引数": {
#     "features": "学習の特徴", "source": "入力の取得元", "symbol": "入力の銘柄",
#     "changes": "置き換える項目"
#   },
#   "戻り値": {"meta": "版の情報"}
# }
def model_meta(features, source="gmo_fx", symbol="USD_JPY", **changes):
    meta = {
        "symbol": symbol,
        "horizon_min": HORIZON_MIN,
        "step_min": 5,
        "source": source,
        "others": [],
        "train_period": {"start_ms": T0, "end_ms": T0 + _TRAIN_MINUTES * MINUTE_MS},
        "features": list(features.names),
        "config": {
            "threshold": 0.5,
            "slippage_spreads": 0.5,
            "atr_multiple": 2.0,
            "fee_rates": {source: 0.00002},
        },
        "scores": {},
        "input": {"source": source, "symbol": symbol, "others": {}, "spread_tables": {}},
        "decision": "change",
        "feature_groups": [],
    }
    return meta | changes


# {
#   "責務": {"save_version": "指定の入力の銘柄の版を保存する"},
#   "処理": ["情報を作って保存する"],
#   "引数": {
#     "root": "模型の保存先",
#     "trained": "学習済みの模型",
#     "source": "取得元",
#     "symbol": "銘柄",
#     "changes": "置き換える項目"
#   },
#   "戻り値": {"value": "版の名前"}
# }
def save_version(root, trained, source="gmo_fx", symbol="USD_JPY", **changes):
    bundle, features = trained
    return save_model(root, bundle, model_meta(features, source, symbol, **changes))


# {
#   "責務": {"save_trial_at": "指定の日時に記録したことにして、試行を保存する"},
#   "処理": ["保存した後に、記録の日時を書き換える"],
#   "引数": {"store": "保存先", "path": "保存先のファイル", "record": "試行", "ts_ms": "日時"},
#   "戻り値": {"id": "試行の番号"}
# }
def save_trial_at(store, path, record, ts_ms):
    number = store.save_trial(record)
    text = datetime.fromtimestamp(ts_ms / 1000, UTC).isoformat(timespec="seconds")
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("UPDATE trials SET logged_at=? WHERE id=?", (text, number))
    return number


# {
#   "責務": {"train_record": "学習の試行の記録を作る"},
#   "処理": ["必須の項目をそろえる"],
#   "引数": {
#     "version": "版の名前",
#     "source": "取得元",
#     "symbol": "銘柄",
#     "horizon": "時間幅(分)",
#     "changes": "置き換える項目"
#   },
#   "戻り値": {"value": "記録"}
# }
def train_record(version, source="gmo_fx", symbol="USD_JPY", horizon=HORIZON_MIN, **changes):
    record = {
        "kind": "train",
        "status": "ok",
        "version": version,
        "symbol": symbol,
        "source": source,
        "horizon_min": horizon,
        "method": "logistic",
        "decision": "change",
        "input": {"source": source, "symbol": symbol},
    }
    return record | changes


# {
#   "責務": {"portfolio_record": "組み合わせの試行の記録を作る"},
#   "処理": ["版ごとの条件を同じ値にする"],
#   "引数": {"versions": "(版, 取得元, 銘柄)の一覧", "adopted": "採用ならTrue", "status": "状態"},
#   "戻り値": {"value": "記録"}
# }
def portfolio_record(versions, adopted=True, status="ok"):
    chosen = [
        {
            "version": version,
            "venue": source,
            "venue_symbol": symbol,
            "horizon_min": HORIZON_MIN,
            "entry": "limit",
            "take_profit_atr": 1.5,
            "excluded_hours": [11],
            "risk_share": 0.01,
            "r_count": 100,
            "r_mean": 0.1,
            "r_var": 1.0,
        }
        for version, source, symbol in versions
    ]
    return {"kind": "portfolio", "status": status, "adopted": adopted, "chosen": chosen}


# {
#   "責務": {"part": "系列の前の部分を返す"},
#   "処理": ["指定の位置で切る"],
#   "引数": {"series": "1分足", "stop": "停止か再起動の指定"},
#   "戻り値": {"value": "系列"}
# }
def part(series, stop):
    return Series(*(getattr(series, name)[:stop] for name in Series.__dataclass_fields__))
