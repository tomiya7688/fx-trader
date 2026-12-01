import json
import math
import pickle
from dataclasses import astuple, replace
from datetime import UTC, datetime
from decimal import Decimal

import numpy as np
import pytest
import sklearn

from fx_trader.models import MINUTE_MS, Bar, Quote, to_ms
from fx_trader.predict import registry
from fx_trader.predict.backtest import Costs
from fx_trader.predict.decision import decide, entry_cost, expected_values
from fx_trader.predict.features import (
    FEATURE_GROUPS,
    FEATURE_VERSION,
    HISTORY_MS,
    build_features,
    feature_names,
)
from fx_trader.predict.indicators import atr
from fx_trader.predict.labels import make_labels
from fx_trader.predict.models import (
    DirectionModel,
    ModelBundle,
    MoveModel,
    RangeModel,
    combine,
    range_confidence,
)
from fx_trader.predict.registry import (
    MODEL_FORMAT,
    ModelMismatch,
    load_model,
    load_signals,
    predict_latest,
    save_model,
    save_signals,
)
from fx_trader.predict.series import (
    load_series,
    resample,
    spread_from_table,
    spread_profile,
    spread_table,
)
from fx_trader.storage import Store

# 月曜日の0時(UTC)
START_MS = to_ms(datetime(2026, 3, 2, tzinfo=UTC))
COUNT = 1000
# 合成データの最後の足が終わる時刻
END_MS = START_MS + COUNT * MINUTE_MS
STEP_MS = 5 * MINUTE_MS
HORIZON_MIN = 15
VERSIONS = {"numpy": np.__version__, "scikit-learn": sklearn.__version__}
# 日本時間の時ごとの仮定スプレッド。JSONと同じく時は文字列。価格の変化より小さくする
TABLE = {str(hour): 0.001 * (hour + 1) for hour in range(24)}
# 版の設定のうち、予測で使う値
CONFIG = {
    "threshold": 0.55,
    "slippage_spreads": 0.5,
    "fee_rates": {"gmo_fx": 0.00002, "bitflyer": 0.0015},
}


# {
#   "責務": {"make_bars": "乱歩の価格の1分足を作る"},
#   "処理": ["種から価格の列を作る", "分と価格の種類ごとにBarを作る"],
#   "引数": {
#     "source": "取得元", "symbol": "銘柄", "seed": "乱数の種",
#     "shifts": "価格の種類と、中値からの差の対応", "minutes": "足を作る分の位置"
#   },
#   "戻り値": {"bars": "足の一覧"}
# }
def make_bars(source, symbol, seed, shifts, minutes):
    steps = np.random.default_rng(seed).normal(0.0, 0.02, max(minutes, default=-1) + 1)
    close = 150.0 + np.cumsum(steps)
    bars = []
    for minute in minutes:
        for price_type, shift in shifts.items():
            price = Decimal(f"{close[minute] + shift:.5f}")
            bars.append(
                Bar(
                    source,
                    symbol,
                    START_MS + minute * MINUTE_MS,
                    price_type,
                    price,
                    price,
                    price,
                    price,
                    "broker",
                )
            )
    return bars


# {
#   "責務": {"fx_bars": "買値と売値のFXの合成の足を作る"},
#   "処理": ["差が0.02の買値と売値の足を作る"],
#   "引数": {"minutes": "足を作る分の位置"},
#   "戻り値": {"bars": "足の一覧"}
# }
def fx_bars(minutes=range(COUNT)):
    return make_bars("gmo_fx", "USD_JPY", 1, {"bid": -0.01, "ask": 0.01}, minutes)


# {
#   "責務": {"crypto_bars": "約定の足だけの暗号資産の合成の足を作る"},
#   "処理": ["約定の足を作る"],
#   "引数": {"symbol": "銘柄", "seed": "乱数の種", "minutes": "足を作る分の位置"},
#   "戻り値": {"bars": "足の一覧"}
# }
def crypto_bars(symbol, seed, minutes=range(COUNT)):
    return make_bars("bitflyer", symbol, seed, {"trade": 0.0}, minutes)


# {
#   "責務": {"train": "特徴と正解から、版にする模型と補正の値を作る"},
#   "処理": ["正解がある行を前半と後半に分ける", "方向と値幅を学習する"],
#   "引数": {
#     "series": "1分足", "others": "他の銘柄の足", "move_kind": "大きさと変化の模型の種類",
#     "groups": "特徴に足す群"
#   },
#   "戻り値": ["模型の組", "学習に使った特徴"]
# }
def train(series, others, move_kind="logistic", groups=()):
    features = build_features(series, step_min=5, others=others, groups=groups)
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
    move = MoveModel(move_kind)
    move.fit(features.matrix[first], labels.change[first])
    return ModelBundle(direction, values, labels.change[second], median, move), features


# {
#   "責務": {"expected_at": "保存しない模型と特徴から、指定の時刻の予測を作る"},
#   "処理": ["時刻の行を選ぶ", "確率と値幅をまとめる"],
#   "引数": {"bundle": "模型の組", "features": "特徴", "ts_ms": "予測の時刻"},
#   "戻り値": {"prediction": "期待する予測"}
# }
def expected_at(bundle, features, ts_ms):
    row = np.flatnonzero(features.ts_ms == ts_ms)
    assert len(row) == 1
    x = features.matrix[row]
    low, mid, high = bundle.range.predict(x)
    confidence = range_confidence(mid, bundle.change_calibrate, bundle.median_calibrate)
    probability = bundle.direction.probability_up(x)
    return combine(features.ts_ms[row], probability, low, mid, high, confidence)[0]


# {
#   "責務": {"basic": "予測の、方向と値幅の項目だけを返す"},
#   "処理": ["建てる判定の項目を除いた先頭の7つを取り出す"],
#   "引数": {"prediction": "予測"},
#   "戻り値": {"values": "比べる値の組"}
# }
def basic(prediction):
    return astuple(prediction)[:7]


# {
#   "責務": {"make_meta": "版の情報を作る"},
#   "処理": ["FXの値を作り、指定の項目を置き換える"],
#   "引数": {"features": "学習の特徴", "changes": "置き換える項目"},
#   "戻り値": {"meta": "版の情報"}
# }
def make_meta(features, **changes):
    meta = {
        "symbol": "USD_JPY",
        "horizon_min": HORIZON_MIN,
        "step_min": 5,
        "source": "gmo_fx",
        "others": [],
        "train_period": {"start_ms": START_MS, "end_ms": END_MS},
        "features": list(features.names),
        "config": CONFIG,
        "scores": {"accuracy": 0.5, "profit": None},
        "input": {"source": "gmo_fx", "symbol": "USD_JPY", "others": {}, "spread_tables": {}},
        "decision": "change",
        "feature_groups": [],
    }
    return meta | changes


# {
#   "責務": {"trained": "FXの合成データで学習した模型を、テストの間で共有する"},
#   "処理": ["一時の保存先に足を保存する", "読み込んで学習する"],
#   "引数": {"tmp_path_factory": "一時フォルダの作成口"},
#   "戻り値": ["模型の組", "学習に使った特徴"]
# }
@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    with Store(tmp_path_factory.mktemp("train") / "t.sqlite3") as opened:
        opened.upsert_bars(fx_bars())
        return train(load_series(opened, "gmo_fx", "USD_JPY", START_MS, END_MS), {})


# {
#   "責務": {"store": "空の一時の保存先を開く"},
#   "処理": ["開いて渡し、終わったら閉じる"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": {"store": "保存先"}
# }
@pytest.fixture
def store(tmp_path):
    with Store(tmp_path / "t.sqlite3") as opened:
        yield opened


# {
#   "責務": {"root": "模型の保存先の一時フォルダを返す"},
#   "処理": ["まだないフォルダの場所を返す"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": {"root": "模型の保存先"}
# }
@pytest.fixture
def root(tmp_path):
    return tmp_path / "models"


# {
#   "責務": {"test_round_trip": "保存した版を読み込むと、同じ予測になることを確認する"},
#   "処理": ["保存して読み込む", "情報と予測を比べる", "最新の予測を比べる"],
#   "引数": {"trained": "学習済みの模型", "store": "保存先", "root": "模型の保存先"},
#   "戻り値": []
# }
def test_round_trip(trained, store, root):
    bundle, features = trained
    meta = make_meta(features)
    version = save_model(root, bundle, meta, now_ms=to_ms(datetime(2026, 11, 27, tzinfo=UTC)))
    assert version == "USD_JPY_15m_20261127T000000000Z"
    loaded, loaded_meta = load_model(root, version)
    added = {"versions": VERSIONS, "feature_version": 5, "model_format": 2}
    assert loaded_meta == meta | added
    # 呼ぶ側の辞書は変えない
    assert not added.keys() & meta.keys()
    x = features.matrix
    assert np.array_equal(loaded.direction.probability_up(x), bundle.direction.probability_up(x))
    for after, before in zip(loaded.range.predict(x), bundle.range.predict(x), strict=True):
        assert np.array_equal(after, before)
    assert np.array_equal(loaded.change_calibrate, bundle.change_calibrate)
    assert np.array_equal(loaded.median_calibrate, bundle.median_calibrate)
    store.upsert_bars(fx_bars())
    prediction = predict_latest(store, root, version, END_MS)
    assert prediction.ts_ms == END_MS
    assert basic(prediction) == basic(expected_at(bundle, features, END_MS))


# {
#   "責務": {"test_feature_groups_round_trip_short": "短い足で足りる群で、予測の列が学習と同じ"},
#   "処理": [
#     "群を足した特徴で学習して保存する",
#     "読み込んだ版の群と列の名前が学習と同じか調べる",
#     "予測が、保存しない模型と特徴の予測と同じか調べる"
#   ],
#   "引数": {"store": "保存先", "root": "模型の保存先"},
#   "戻り値": []
# }
def test_feature_groups_round_trip_short(store, root):
    store.upsert_bars(fx_bars())
    series = load_series(store, "gmo_fx", "USD_JPY", START_MS, END_MS)
    groups = ["session", "round", "events"]
    bundle, features = train(series, {}, groups=groups)
    assert features.names == feature_names([], groups)
    meta = make_meta(features, feature_groups=groups)
    version = save_model(root, bundle, meta, now_ms=END_MS)
    assert load_model(root, version)[1]["feature_groups"] == groups
    prediction = predict_latest(store, root, version, END_MS)
    assert prediction.ts_ms == END_MS
    assert basic(prediction) == basic(expected_at(bundle, features, END_MS))


# {
#   "責務": {"test_default_name_uses_the_clock": "時刻を省くと現在のUTCの名前になることを確認する"},
#   "処理": ["保存して、名前の時刻が保存の前後の間か調べる"],
#   "引数": {"trained": "学習済みの模型", "root": "模型の保存先"},
#   "戻り値": []
# }
def test_default_name_uses_the_clock(trained, root):
    bundle, features = trained
    before = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    version = save_model(root, bundle, make_meta(features))
    after = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    prefix = "USD_JPY_15m_"
    assert version.startswith(prefix)
    assert before <= version[len(prefix) :][: len(before)] <= after


# {
#   "責務": {"test_threshold_from_config": "版の設定の下限で方向を決めることを確認する"},
#   "処理": ["下限が違う2つの版で予測する"],
#   "引数": {"trained": "学習済みの模型", "store": "保存先", "root": "模型の保存先"},
#   "戻り値": []
# }
def test_threshold_from_config(trained, store, root):
    bundle, features = trained
    store.upsert_bars(fx_bars())
    directions = []
    for threshold in (0.5, 1.01):
        meta = make_meta(features, config=CONFIG | {"threshold": threshold})
        version = save_model(root, bundle, meta)
        directions.append(predict_latest(store, root, version, END_MS).direction)
    assert directions[0] != 0
    assert directions[1] == 0


# {
#   "責務": {"test_no_overwrite": "同じ名前になる版を上書きしないことを確認する"},
#   "処理": ["同じ時刻で3回保存する", "別の名前で、前の版が変わらないことを調べる"],
#   "引数": {"trained": "学習済みの模型", "root": "模型の保存先"},
#   "戻り値": []
# }
def test_no_overwrite(trained, root):
    bundle, features = trained
    first = save_model(root, bundle, make_meta(features, scores={"run": 1}), now_ms=END_MS)
    saved = {path.name: path.read_bytes() for path in (root / first).iterdir()}
    second = save_model(root, bundle, make_meta(features, scores={"run": 2}), now_ms=END_MS)
    # 情報がない作りかけのフォルダも使わない
    (root / second / "meta.json").unlink()
    third = save_model(root, bundle, make_meta(features, scores={"run": 3}), now_ms=END_MS)
    assert [second, third] == [f"{first}_2", f"{first}_3"]
    assert {path.name: path.read_bytes() for path in (root / first).iterdir()} == saved
    assert sorted(saved) == ["meta.json", "models.pkl"]
    assert load_model(root, first)[1]["scores"] == {"run": 1}
    assert load_model(root, third)[1]["scores"] == {"run": 3}
    assert not (root / second / "meta.json").exists()


# {
#   "責務": {"test_incomplete_version": "情報がないフォルダは版として読まないことを確認する"},
#   "処理": ["情報を消して読み込む"],
#   "引数": {"trained": "学習済みの模型", "root": "模型の保存先"},
#   "戻り値": []
# }
def test_incomplete_version(trained, root):
    bundle, features = trained
    version = save_model(root, bundle, make_meta(features))
    (root / version / "meta.json").unlink()
    with pytest.raises(FileNotFoundError):
        load_model(root, version)


# {
#   "責務": {"test_missing_meta_key": "必要な項目がない情報を保存しないことを確認する"},
#   "処理": ["項目を1つ消して保存する", "何も作られないことを調べる"],
#   "引数": {"trained": "学習済みの模型", "root": "模型の保存先", "key": "消す項目"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    "key",
    [
        "symbol",
        "horizon_min",
        "step_min",
        "source",
        "others",
        "train_period",
        "features",
        "config",
        "scores",
        "input",
        "decision",
    ],
)
def test_missing_meta_key(trained, root, key):
    bundle, features = trained
    meta = make_meta(features)
    del meta[key]
    with pytest.raises(ValueError, match=key):
        save_model(root, bundle, meta)
    assert not root.exists()


INPUT = {"source": "gmo_fx", "symbol": "USD_JPY", "others": {}, "spread_tables": {}}


# {
#   "責務": {"test_bad_meta": "使えない値の情報を保存しないことを確認する"},
#   "処理": ["項目を置き換えて保存する", "何も作られないことを調べる"],
#   "引数": {"trained": "学習済みの模型", "root": "模型の保存先", "changes": "置き換える項目"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    "changes",
    [
        {"scores": {"count": np.int64(1)}},
        {"scores": {"accuracy": float("nan")}},
        {"scores": {"model": object()}},
        {"symbol": "../USD"},
        {"symbol": "USD/JPY"},
        {"horizon_min": 0},
        {"step_min": "5"},
        {"others": "EUR_JPY"},
        {"config": []},
        {"input": {key: value for key, value in INPUT.items() if key != "spread_tables"}},
        # 特徴の他の銘柄と、入力の対応が合わない
        {"input": INPUT | {"others": {"EUR_JPY": "EUR_JPY"}}},
        {"decision": "unknown"},
        {"decision": None},
    ],
)
def test_bad_meta(trained, root, changes):
    bundle, features = trained
    with pytest.raises(ValueError):
        save_model(root, bundle, make_meta(features, **changes))
    assert not root.exists()


# {
#   "責務": {"test_unpicklable_models": "模型を保存できない場合に何も残さないことを確認する"},
#   "処理": ["保存できない値を入れて保存する"],
#   "引数": {"trained": "学習済みの模型", "root": "模型の保存先"},
#   "戻り値": []
# }
def test_unpicklable_models(trained, root):
    bundle, features = trained
    with pytest.raises(pickle.PicklingError):
        save_model(root, replace(bundle, change_calibrate=lambda: 0), make_meta(features))
    assert not root.exists()


# {
#   "責務": {"test_failed_write_leaves_nothing": "書き込みの失敗で版を残さないことを確認する"},
#   "処理": ["文字にできない値を入れて、書き込みを失敗させる"],
#   "引数": {"trained": "学習済みの模型", "root": "模型の保存先"},
#   "戻り値": []
# }
def test_failed_write_leaves_nothing(trained, root):
    bundle, features = trained
    # 対のない代用符号は、JSONの文字列にはできてもUTF-8で書けない
    with pytest.raises(UnicodeEncodeError):
        save_model(root, bundle, make_meta(features, scores={"note": "\ud800"}))
    assert list(root.iterdir()) == []


# {
#   "責務": {"test_feature_mismatch": "特徴かライブラリの版が違う版を読まないことを確認する"},
#   "処理": [
#     "保存した情報を書き換える",
#     "模型のファイルを壊し、読み出す前に失敗することを調べる"
#   ],
#   "引数": {"trained": "学習済みの模型", "root": "模型の保存先", "changes": "書き換える項目"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    "changes",
    [
        {"features": ["ret_5"]},
        {"features": None},
        {"others": ["EUR_JPY"]},
        {"others": None},
        {"feature_groups": ["trend"]},
        {"feature_groups": ["nope"]},
        {"feature_groups": "trend"},
        {"versions": VERSIONS | {"numpy": "0.0.0"}},
        {"versions": VERSIONS | {"scikit-learn": "0.0.0"}},
        {"versions": None},
        {"feature_version": 1},
        {"feature_version": 2},
        {"feature_version": 4},
        {"feature_version": "5"},
        {"feature_version": "2"},
        {"feature_groups": ["events"]},
        {"feature_groups": ["unknown"]},
        {"feature_groups": [["events"]]},
        {"feature_groups": "events"},
        {"feature_groups": None},
        {"feature_version": None},
        {"model_format": 1},
        {"model_format": 3},
        {"model_format": "2"},
        {"model_format": None},
        {"decision": "unknown"},
    ],
)
def test_feature_mismatch(trained, root, changes):
    bundle, features = trained
    version = save_model(root, bundle, make_meta(features))
    path = root / version / "meta.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps(meta | changes), encoding="utf-8")
    (root / version / "models.pkl").write_bytes(b"not a pickle")
    with pytest.raises(ModelMismatch):
        load_model(root, version)


# {
#   "責務": {"test_outside_root": "保存先の外を指す版の名前を拒否することを確認する"},
#   "処理": ["外に正しい版を作る", "外を指すいろいろな名前で読み込む"],
#   "引数": {"trained": "学習済みの模型", "root": "模型の保存先", "tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_outside_root(trained, root, tmp_path):
    bundle, features = trained
    outside = tmp_path / "outside"
    version = save_model(outside, bundle, make_meta(features))
    root.mkdir()
    names = [
        "",
        ".",
        "..",
        f"../outside/{version}",
        f"..\\outside\\{version}",
        str(outside / version),
        f"x/../../outside/{version}",
        "a/b",
    ]
    for name in names:
        with pytest.raises(ValueError):
            load_model(root, name)


# {
#   "責務": {"test_link_to_outside": "保存先の中の、外を指すリンクを拒否することを確認する"},
#   "処理": ["外の版を指すジャンクションを中に作る", "読み込みが失敗することを調べる"],
#   "引数": {"trained": "学習済みの模型", "root": "模型の保存先", "tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_link_to_outside(trained, root, tmp_path):
    winapi = pytest.importorskip("_winapi")
    bundle, features = trained
    outside = tmp_path / "outside"
    version = save_model(outside, bundle, make_meta(features))
    root.mkdir()
    winapi.CreateJunction(str(outside / version), str(root / version))
    with pytest.raises(ValueError):
        load_model(root, version)


# {
#   "責務": {"test_input_source": "版の入力の取得元と保存した表で予測することを確認する"},
#   "処理": [
#     "取引先の約定の足だけを保存し、気配は保存しない",
#     "学習の取得元と違う入力を持つ版で予測する",
#     "取引先の足と保存した表から作った予測と比べる"
#   ],
#   "引数": {"store": "保存先", "root": "模型の保存先"},
#   "戻り値": []
# }
def test_input_source(store, root):
    store.upsert_bars(crypto_bars("BTC_JPY", 2) + crypto_bars("ETH_JPY", 3))
    spread_at = spread_from_table(TABLE, "bitflyer")
    series, other = (
        load_series(store, "bitflyer", symbol, START_MS, END_MS, spread_at)
        for symbol in ("BTC_JPY", "ETH_JPY")
    )
    bundle, features = train(series, {"ETH": other})
    meta = make_meta(
        features,
        symbol="BTC",
        source="gmo_crypto",
        others=["ETH"],
        input={
            "source": "bitflyer",
            "symbol": "BTC_JPY",
            "others": {"ETH": "ETH_JPY"},
            "spread_tables": {"BTC_JPY": TABLE, "ETH_JPY": TABLE},
        },
    )
    version = save_model(root, bundle, meta)
    prediction = predict_latest(store, root, version, END_MS)
    assert basic(prediction) == basic(expected_at(bundle, features, END_MS))
    # 他の銘柄の最新の足がなければ、予測の時刻の行ができない
    later = END_MS + STEP_MS
    store.upsert_bars(crypto_bars("BTC_JPY", 2, range(COUNT, COUNT + 5)))
    assert predict_latest(store, root, version, later) is None
    store.upsert_bars(crypto_bars("ETH_JPY", 3, range(COUNT, COUNT + 5)))
    assert predict_latest(store, root, version, later).ts_ms == later


# {
#   "責務": {"test_stale_data": "最新の足が2分より古い場合にNoneになることを確認する"},
#   "処理": ["足の終わりから2分の時と、それより後で予測する"],
#   "引数": {"trained": "学習済みの模型", "store": "保存先", "root": "模型の保存先"},
#   "戻り値": []
# }
def test_stale_data(trained, store, root):
    bundle, features = trained
    store.upsert_bars(fx_bars())
    version = save_model(root, bundle, make_meta(features))
    limit = END_MS + 2 * MINUTE_MS
    assert predict_latest(store, root, version, limit).ts_ms == END_MS
    assert predict_latest(store, root, version, limit + 1) is None


# {
#   "責務": {"test_only_complete_bars": "予測の時点で終わっていない足を使わないことを確認する"},
#   "処理": [
#     "最後の足が終わる直前の時刻で予測する",
#     "後の足を追加しても、同じ時刻の予測が変わらないことを調べる"
#   ],
#   "引数": {"trained": "学習済みの模型", "store": "保存先", "root": "模型の保存先"},
#   "戻り値": []
# }
def test_only_complete_bars(trained, store, root):
    bundle, features = trained
    store.upsert_bars(fx_bars())
    version = save_model(root, bundle, make_meta(features))
    before = predict_latest(store, root, version, END_MS - 1)
    assert basic(before) == basic(expected_at(bundle, features, END_MS - STEP_MS))
    latest = predict_latest(store, root, version, END_MS)
    shifts = {"bid": 30.0, "ask": 31.0}
    store.upsert_bars(make_bars("gmo_fx", "USD_JPY", 9, shifts, range(COUNT, COUNT + 10)))
    assert predict_latest(store, root, version, END_MS) == latest


# {
#   "責務": {"test_missing_row": "最新の予測の時刻の行がなければNoneになることを確認する"},
#   "処理": ["直近に欠けがある足で予測する", "古い時刻の行で代用しないことを調べる"],
#   "引数": {"trained": "学習済みの模型", "store": "保存先", "root": "模型の保存先"},
#   "戻り値": []
# }
def test_missing_row(trained, store, root):
    bundle, features = trained
    store.upsert_bars(fx_bars([m for m in range(COUNT) if m != COUNT - 30]))
    version = save_model(root, bundle, make_meta(features))
    assert predict_latest(store, root, version, END_MS) is None
    # 欠けより前の時刻は予測できる
    earlier = END_MS - 30 * MINUTE_MS
    assert predict_latest(store, root, version, earlier).ts_ms == earlier


# {
#   "責務": {"test_not_enough_history": "足がないか足りない場合にNoneになることを確認する"},
#   "処理": ["空の保存先と、短い足で予測する"],
#   "引数": {
#     "trained": "学習済みの模型", "store": "保存先", "root": "模型の保存先",
#     "count": "保存する足の分の数"
#   },
#   "戻り値": []
# }
@pytest.mark.parametrize("count", [0, 100])
def test_not_enough_history(trained, store, root, count):
    bundle, features = trained
    store.upsert_bars(fx_bars(range(COUNT - count, COUNT)))
    version = save_model(root, bundle, make_meta(features))
    assert predict_latest(store, root, version, END_MS) is None


# {
#   "責務": {"test_spread_table_round_trip": "表をJSONにして戻しても同じ値になることを確認する"},
#   "処理": ["気配から表を作る", "JSONを通して関数にし、気配から作る関数と比べる"],
#   "引数": {"store": "保存先"},
#   "戻り値": []
# }
def test_spread_table_round_trip(store):
    store.insert_quotes(
        [
            Quote("bitflyer", "BTC_JPY", START_MS + i, Decimal(100), Decimal(101 + i))
            for i in range(10)
        ]
    )
    table = spread_table(store, "bitflyer", "BTC_JPY")
    # UTCの0時は日本時間の9時
    assert table == {9: 9.0}
    spread_at = spread_from_table(json.loads(json.dumps(table)), "bitflyer BTC_JPY")
    assert spread_at(START_MS) == spread_profile(store, "bitflyer", "BTC_JPY")(START_MS) == 9.0
    with pytest.raises(ValueError, match="bitflyer BTC_JPY"):
        spread_at(START_MS + 3_600_000)


# {
#   "責務": {"test_missing_feature_version": "特徴の版番号がない版を読まないことを確認する"},
#   "処理": [
#     "呼び出し元が指定した版番号は、今の版番号に置き換わることを調べる",
#     "版番号を消して模型のファイルを壊し、読み出す前に失敗することを調べる"
#   ],
#   "引数": {"trained": "学習済みの模型", "root": "模型の保存先"},
#   "戻り値": []
# }
def test_missing_feature_version(trained, root):
    bundle, features = trained
    version = save_model(root, bundle, make_meta(features, feature_version=1))
    assert load_model(root, version)[1]["feature_version"] == FEATURE_VERSION == 5
    path = root / version / "meta.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    del meta["feature_version"]
    path.write_text(json.dumps(meta), encoding="utf-8")
    (root / version / "models.pkl").write_bytes(b"not a pickle")
    with pytest.raises(ModelMismatch, match="版番号"):
        load_model(root, version)


# {
#   "責務": {"test_model_format": "版の形式の番号がないか違う版を読まないことを確認する"},
#   "処理": [
#     "呼び出し元が指定した形式の番号は、今の番号に置き換わることを調べる",
#     "番号を消すか変えて模型のファイルを壊し、読み出す前に失敗することを調べる"
#   ],
#   "引数": {"trained": "学習済みの模型", "root": "模型の保存先", "number": "書き換える番号"},
#   "戻り値": []
# }
@pytest.mark.parametrize("number", [None, 1])
def test_model_format(trained, root, number):
    bundle, features = trained
    version = save_model(root, bundle, make_meta(features, model_format=1))
    assert load_model(root, version)[1]["model_format"] == MODEL_FORMAT == 2
    path = root / version / "meta.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    del meta["model_format"]
    if number is not None:
        meta["model_format"] = number
    path.write_text(json.dumps(meta), encoding="utf-8")
    (root / version / "models.pkl").write_bytes(b"not a pickle")
    with pytest.raises(ModelMismatch, match="形式"):
        load_model(root, version)


# {
#   "責務": {"test_missing_decision": "方式がない版を読まないことを確認する"},
#   "処理": ["保存した情報から方式を消して模型のファイルを壊し、読み出す前に失敗することを調べる"],
#   "引数": {"trained": "学習済みの模型", "root": "模型の保存先"},
#   "戻り値": []
# }
def test_missing_decision(trained, root):
    bundle, features = trained
    version = save_model(root, bundle, make_meta(features))
    path = root / version / "meta.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    del meta["decision"]
    path.write_text(json.dumps(meta), encoding="utf-8")
    (root / version / "models.pkl").write_bytes(b"not a pickle")
    with pytest.raises(ModelMismatch, match="方式"):
        load_model(root, version)


# {
#   "責務": {
#     "test_prediction_has_decision": "予測に方式、期待値、費用、建てる向きが入ることを確認する"
#   },
#   "処理": [
#     "方式ごとに版を保存して予測する",
#     "最後の足の終値とスプレッド、版の手数料とすべりから求めた値と比べる"
#   ],
#   "引数": {
#     "trained": "学習済みの模型", "store": "保存先", "root": "模型の保存先",
#     "decision": "建てる判定の方式"
#   },
#   "戻り値": []
# }
@pytest.mark.parametrize("decision", ["direction_size", "change", "agree"])
def test_prediction_has_decision(trained, store, root, decision):
    bundle, features = trained
    store.upsert_bars(fx_bars())
    version = save_model(root, bundle, make_meta(features, decision=decision))
    prediction = predict_latest(store, root, version, END_MS)
    series = load_series(store, "gmo_fx", "USD_JPY", START_MS, END_MS, prefer_quotes=True)
    x = features.matrix[features.ts_ms == END_MS]
    prob_up = bundle.direction.probability_up(x)
    size, change = bundle.move.predict(x)
    cost = entry_cost(series.close[-1], series.spread[-1], Costs(0.00002, 0.5))
    by_size, by_change = expected_values(prob_up, size, change)
    assert prediction.decision == decision
    assert prediction.ev_direction_size == pytest.approx(float(by_size[0]))
    assert prediction.ev_change == pytest.approx(float(by_change[0]))
    assert prediction.cost == pytest.approx(float(cost))
    assert prediction.entry == int(decide(decision, prob_up, size, change, cost)[0])
    assert type(prediction.entry) is int
    assert all(math.isfinite(value) for value in (prediction.cost, prediction.ev_change))


# {
#   "責務": {
#     "test_wide_spread_quotes_do_not_enter": "スプレッドが広い気配では建てないことを確認する"
#   },
#   "処理": ["買値と売値の差を大きくした足で予測し、建てる向きが0であることを調べる"],
#   "引数": {"trained": "学習済みの模型", "store": "保存先", "root": "模型の保存先"},
#   "戻り値": []
# }
def test_wide_spread_quotes_do_not_enter(store, root):
    store.upsert_bars(fx_bars())
    # 木の模型は学習の範囲の外の入力でも、学習の値の範囲で予測する
    series = load_series(store, "gmo_fx", "USD_JPY", START_MS, END_MS)
    bundle, features = train(series, {}, move_kind="boosting")
    store.upsert_bars(make_bars("gmo_fx", "USD_JPY", 1, {"bid": -0.5, "ask": 0.5}, range(COUNT)))
    for decision in ("direction_size", "change", "agree"):
        version = save_model(root, bundle, make_meta(features, decision=decision))
        prediction = predict_latest(store, root, version, END_MS)
        assert prediction.cost > 1.9
        assert prediction.entry == 0
    # 同じ版でも、狭い気配では費用が小さい
    store.upsert_bars(fx_bars())
    assert predict_latest(store, root, version, END_MS).cost < 0.1


# {
#   "責務": {"make_signals": "保存する形の、3行の合図を作る"},
#   "処理": ["項目ごとの配列を作り、指定の項目を置き換える"],
#   "引数": {"changes": "置き換える項目"},
#   "戻り値": {"arrays": "名前と配列の対応"}
# }
def make_signals(**changes):
    arrays = {
        "ts_ms": END_MS + np.arange(3, dtype=np.int64) * MINUTE_MS,
        "direction": np.array([1, 0, -1], dtype=np.int8),
        "ev": np.array([0.1, np.nan, -0.2]),
        "cost": np.array([0.04, 0.04, 0.05]),
        "stop_width": np.array([0.3, np.nan, 0.4]),
        "atr": np.array([0.15, np.nan, 0.2]),
        "hour": np.array([9, 9, 10], dtype=np.int8),
        "vote": np.array([-1, 0, 1], dtype=np.int8),
        "weight": np.array([1.0, 0.0, 0.5]),
    }
    return arrays | changes


# {
#   "責務": {"test_signals_round_trip": "合図を保存して、型と値が同じまま読めることを確認する"},
#   "処理": [
#     "版に合図を保存して読み、版のファイルと模型の読み込みを調べる",
#     "2回目の保存が失敗し、ファイルが変わらないことを調べる"
#   ],
#   "引数": {"trained": "学習済みの模型", "root": "模型の保存先"},
#   "戻り値": []
# }
def test_signals_round_trip(trained, root):
    bundle, features = trained
    version = save_model(root, bundle, make_meta(features))
    arrays = make_signals()
    save_signals(root, version, arrays)
    loaded = load_signals(root, version)
    assert type(loaded) is dict
    assert set(loaded) == set(arrays)
    for name, values in arrays.items():
        assert loaded[name].dtype == values.dtype
        assert np.array_equal(loaded[name], values, equal_nan=True)
    names = sorted(path.name for path in (root / version).iterdir())
    assert names == ["meta.json", "models.pkl", "signals.npz"]
    load_model(root, version)
    saved = (root / version / "signals.npz").read_bytes()
    with pytest.raises(FileExistsError):
        save_signals(root, version, make_signals(ev=np.zeros(3)))
    assert (root / version / "signals.npz").read_bytes() == saved


# {
#   "責務": {"test_missing_signals": "版か合図がない場合に、読み書きが失敗することを確認する"},
#   "処理": ["ない版、合図がない版、作りかけの版を調べる"],
#   "引数": {"trained": "学習済みの模型", "root": "模型の保存先"},
#   "戻り値": []
# }
def test_missing_signals(trained, root):
    bundle, features = trained
    with pytest.raises(FileNotFoundError):
        save_signals(root, "USD_JPY_none", make_signals())
    with pytest.raises(FileNotFoundError):
        load_signals(root, "USD_JPY_none")
    version = save_model(root, bundle, make_meta(features))
    with pytest.raises(FileNotFoundError):
        load_signals(root, version)
    save_signals(root, version, make_signals())
    # 情報がないフォルダは作りかけなので、合図も読まない
    (root / version / "meta.json").unlink()
    with pytest.raises(FileNotFoundError):
        load_signals(root, version)


# {
#   "責務": {"test_bad_signals": "項目か形が違う合図を保存しないことを確認する"},
#   "処理": ["項目の不足と追加、長さと次元の違い、数値でない型、多数決の向きの型と値を調べる"],
#   "引数": {"trained": "学習済みの模型", "root": "模型の保存先", "changes": "置き換える項目"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    "changes",
    [
        {"ev": None},
        {"vote": None},
        {"vote": np.array([2, 0, 0], dtype=np.int8)},
        {"vote": np.array([1.0, 0.0, -1.0])},
        {"extra": np.zeros(3)},
        {"cost": np.zeros(2)},
        {"atr": np.zeros((3, 1))},
        {"hour": np.array([1, "a", None], dtype=object)},
    ],
)
def test_bad_signals(trained, root, changes):
    bundle, features = trained
    version = save_model(root, bundle, make_meta(features))
    arrays = {name: value for name, value in make_signals(**changes).items() if value is not None}
    with pytest.raises(ValueError):
        save_signals(root, version, arrays)
    assert sorted(path.name for path in (root / version).iterdir()) == ["meta.json", "models.pkl"]


# {
#   "責務": {
#     "test_failed_signal_write_leaves_nothing": "合図の書き込みの失敗を残さないことを確認する"
#   },
#   "処理": ["途中まで書いて失敗させ、版のファイルを調べる"],
#   "引数": {
#     "trained": "学習済みの模型", "root": "模型の保存先", "monkeypatch": "差し替えの道具"
#   },
#   "戻り値": []
# }
def test_failed_signal_write_leaves_nothing(trained, root, monkeypatch):
    bundle, features = trained
    version = save_model(root, bundle, make_meta(features))

    # {
    #   "責務": {"fail": "途中まで書いて失敗する"},
    #   "処理": ["数バイト書いて例外を出す"],
    #   "引数": {"file": "書き込み先", "arrays": "配列"},
    #   "戻り値": [],
    #   "エラー": {"OSError": "常に"}
    # }
    def fail(file, **arrays):
        file.write(b"PK")
        raise OSError("disk full")

    monkeypatch.setattr(np, "savez_compressed", fail)
    with pytest.raises(OSError, match="disk full"):
        save_signals(root, version, make_signals())
    assert sorted(path.name for path in (root / version).iterdir()) == ["meta.json", "models.pkl"]


# {
#   "責務": {
#     "test_load_signals_rejects_outside_root": "保存先の外の版の合図を拒否することを確認する"
#   },
#   "処理": [
#     "外の版に合図を保存する",
#     "外を指す名前と、外を指すジャンクションで、読み書きが失敗することを調べる"
#   ],
#   "引数": {"trained": "学習済みの模型", "root": "模型の保存先", "tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_load_signals_rejects_outside_root(trained, root, tmp_path):
    bundle, features = trained
    outside = tmp_path / "outside"
    version = save_model(outside, bundle, make_meta(features))
    save_signals(outside, version, make_signals())
    root.mkdir()
    names = [
        "",
        ".",
        "..",
        f"../outside/{version}",
        f"..\\outside\\{version}",
        str(outside / version),
        f"x/../../outside/{version}",
        "a/b",
    ]
    for name in names:
        with pytest.raises(ValueError):
            load_signals(root, name)
        with pytest.raises(ValueError):
            save_signals(root, name, make_signals())
    winapi = pytest.importorskip("_winapi")
    winapi.CreateJunction(str(outside / version), str(root / version))
    with pytest.raises(ValueError):
        load_signals(root, version)
    with pytest.raises(ValueError):
        save_signals(root, version, make_signals())


# {
#   "責務": {
#     "test_predicts_only_inside_the_window": "時間幅の窓の外の時刻は、予測がNoneになる"
#   },
#   "処理": ["翌日の昼まで続く足を保存し、時間幅を指定した版で、指定の時刻の予測をする"],
#   "引数": {
#     "trained": "学習済みの模型", "store": "保存先", "root": "模型の保存先",
#     "horizon_min": "版の時間幅", "minute": "予測の時刻の、最初の足からの分",
#     "inside": "窓の中ならTrue"
#   },
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("horizon_min", "minute", "inside"),
    [
        # 分870は日本時間の23時30分、990は翌日の1時30分、1320は7時
        (15, 995, True),
        (240, 870, True),
        (240, 875, False),
        (1440, 990, True),
        (1440, 995, False),
        (1440, 1200, False),
        (1440, 1320, True),
    ],
)
def test_predicts_only_inside_the_window(trained, store, root, horizon_min, minute, inside):
    bundle, features = trained
    store.upsert_bars(fx_bars(range(1400)))
    version = save_model(root, bundle, make_meta(features, horizon_min=horizon_min))
    now_ms = START_MS + minute * MINUTE_MS
    prediction = predict_latest(store, root, version, now_ms)
    if inside:
        assert prediction.ts_ms == now_ms
    else:
        assert prediction is None


# {
#   "責務": {
#     "test_prediction_loads_the_whole_history_of_its_time":
#       "予測の時刻から履歴の長さより前までの足を、読み込むことを確認する"
#   },
#   "処理": [
#     "足の読み込みの開始の時刻を記録して、最後の足の少し後の時刻で予測する",
#     "開始が、予測の時刻の履歴の長さ前以前になることを調べる"
#   ],
#   "引数": {
#     "trained": "学習済みの模型", "store": "保存先", "root": "模型の保存先",
#     "monkeypatch": "読み込みの差し替え"
#   },
#   "戻り値": []
# }
def test_prediction_loads_the_whole_history_of_its_time(trained, store, root, monkeypatch):
    bundle, features = trained
    store.upsert_bars(fx_bars())
    version = save_model(root, bundle, make_meta(features))
    starts = []

    # {
    #   "責務": {"spy": "読み込みの開始の時刻を記録して、本物の読み込みを呼ぶ"},
    #   "処理": ["開始の時刻を足して、足を読み込む"],
    #   "引数": {"args": "load_seriesの引数", "options": "名前付きの引数"},
    #   "戻り値": {"series": "中値の足"}
    # }
    def spy(*args, **options):
        starts.append(args[3])
        return load_series(*args, **options)

    monkeypatch.setattr(registry, "load_series", spy)
    prediction = predict_latest(store, root, version, END_MS + MINUTE_MS)
    assert prediction.ts_ms == END_MS
    assert starts and max(starts) <= prediction.ts_ms - HISTORY_MS


# {
#   "責務": {"test_v2_version_is_rejected": "特徴の版2の版を読まないことを確認する"},
#   "処理": [
#     "保存した版の情報を、版2の形(版番号2、特徴の群なし)に書き換える",
#     "模型のファイルを壊して、読み出す前にModelMismatchになることを調べる"
#   ],
#   "引数": {"trained": "学習済みの模型", "store": "保存先", "root": "模型の保存先"},
#   "戻り値": []
# }
def test_v2_version_is_rejected(trained, store, root):
    bundle, features = trained
    version = save_model(root, bundle, make_meta(features))
    path = root / version / "meta.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    del meta["feature_groups"]
    path.write_text(json.dumps(meta | {"feature_version": 2}), encoding="utf-8")
    (root / version / "models.pkl").write_bytes(b"not a pickle")
    with pytest.raises(ModelMismatch, match="版番号"):
        load_model(root, version)
    with pytest.raises(ModelMismatch, match="版番号"):
        predict_latest(store, root, version, END_MS)


# {
#   "責務": {
#     "test_save_rejects_unknown_feature_groups":
#       "知らない形の特徴の群の版は保存しないことを確かめる"
#   },
#   "処理": ["保存が失敗して、フォルダができないことを調べる"],
#   "引数": {"trained": "学習済みの模型", "root": "模型の保存先", "groups": "不正な群"},
#   "戻り値": []
# }
@pytest.mark.parametrize("groups", [None, "events", ["unknown"], [["events"]]])
def test_save_rejects_unknown_feature_groups(trained, root, groups):
    bundle, features = trained
    with pytest.raises(ValueError, match="feature_groups"):
        save_model(root, bundle, make_meta(features, feature_groups=groups))
    assert not root.exists()


# {
#   "責務": {
#     "test_feature_groups_round_trip":
#       "版に保存した群で、予測の列と名前が学習と同じになることを確認する"
#   },
#   "処理": [
#     "20日の変化がそろう長さの足を保存し、全部の群の特徴で学習して版を保存する",
#     "最新の予測を、保存しない模型と学習の特徴から作った予測と比べる"
#   ],
#   "引数": {"store": "保存先", "root": "模型の保存先"},
#   "戻り値": []
# }
def test_feature_groups_round_trip(store, root):
    # 日足の群は21日分の完了した日が要るので、約35日分にする
    count = 50_000
    end_ms = START_MS + count * MINUTE_MS
    store.upsert_bars(fx_bars(range(count)))
    series = load_series(store, "gmo_fx", "USD_JPY", START_MS, end_ms)
    groups = tuple(group for group in FEATURE_GROUPS if group != "macro")
    bundle, features = train(series, {}, groups=groups)
    version = save_model(root, bundle, make_meta(features, feature_groups=list(groups)))
    meta = load_model(root, version)[1]
    assert meta["feature_groups"] == list(groups)
    assert meta["features"] == list(features.names)
    assert set(FEATURE_GROUPS["levels"]) <= set(meta["features"])
    prediction = predict_latest(store, root, version, end_ms)
    assert basic(prediction) == basic(expected_at(bundle, features, end_ms))


# {
#   "責務": {"long_bars": "240分の足のATRが求まる長さの、予測の入力を作る"},
#   "処理": ["合成の足を保存して読み込み、240分の足のATRを求める"],
#   "引数": {"store": "保存先", "count": "足の分の数"},
#   "戻り値": ["予測の時刻", "予測の時刻までに終わった最後の240分の足のATR"]
# }
def long_bars(store, count):
    store.upsert_bars(fx_bars(range(count)))
    end_ms = START_MS + count * MINUTE_MS
    series = load_series(store, "gmo_fx", "USD_JPY", START_MS, end_ms)
    bars = resample(series, 240)
    finished = bars.ts_ms + 240 * MINUTE_MS <= end_ms
    width = atr(bars.high[finished], bars.low[finished], bars.close[finished], 14)[-1]
    return end_ms, float(width)


# 1日後を足す前の形の情報を持つ1440の版は、そのまま読めて、損切りの幅も変わらない
def test_old_1440_version_loads(trained, store, root):
    bundle, features = trained
    config = CONFIG | {"atr_multiple": 2.0}
    meta = make_meta(features, horizon_min=1440, step_min=60, config=config)
    version = save_model(root, bundle, meta)
    # 月曜の日本時間9時から62時間後は、水曜の23時
    end_ms, width = long_bars(store, 62 * 60)

    loaded, loaded_meta = load_model(root, version)
    assert loaded_meta["horizon_min"] == 1440
    prediction = predict_latest(store, root, version, end_ms)
    assert prediction.ts_ms == end_ms
    series = load_series(store, "gmo_fx", "USD_JPY", START_MS, end_ms)
    signal = registry.predict_from_series(loaded, loaded_meta, series, {}, end_ms)
    assert signal.stop_width == pytest.approx(2.0 * width, rel=1e-12)
    assert signal.atr == pytest.approx(width, rel=1e-12)


# 1日後の版の損切りの幅は、240分の足のATRに倍率と√6を掛けた値になる
def test_day_version_signal(trained, store, root):
    bundle, features = trained
    config = CONFIG | {"atr_multiple": 2.0}
    meta = make_meta(features, horizon_min=11440, step_min=60, config=config)
    version = save_model(root, bundle, meta)
    assert version.startswith("USD_JPY_11440m_")
    end_ms, width = long_bars(store, 62 * 60)

    loaded, loaded_meta = load_model(root, version)
    series = load_series(store, "gmo_fx", "USD_JPY", START_MS, end_ms)
    signal = registry.predict_from_series(loaded, loaded_meta, series, {}, end_ms)
    assert signal.horizon_min == 11440
    assert signal.stop_width == pytest.approx(2.0 * width * 6**0.5, rel=1e-12)
    # 利益確定の幅に使う値は、合図の保存と同じく損切りの幅÷倍率
    assert signal.atr == pytest.approx(signal.stop_width / 2.0, rel=1e-12)
