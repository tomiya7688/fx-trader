# {
#   "責務": {"test_pooled_symbols": "銘柄をまとめて学ぶ設定(pool_symbols)の本番の経路を確かめる"}
# }
import numpy as np
import pytest
from pipeline_data import small_config

from fx_trader.predict.evaluate import _Peer, _pooled, train
from fx_trader.predict.features import build_features
from fx_trader.predict.models import WithSymbol
from fx_trader.predict.registry import load_model
from fx_trader.predict.series import load_series
from fx_trader.storage import Store

pytestmark = pytest.mark.usefixtures("light_training")


# {
#   "責務": {"test_pooled_takes_only_valid_peer_rows_inside_the_period":
#     "他の銘柄の行は、対象の期間の中の正解のある行だけを足すことを確かめる"},
#   "処理": ["期間の外と正解のない行は入らず、番号の列が付く"],
#   "引数": {},
#   "戻り値": []
# }
def test_pooled_takes_only_valid_peer_rows_inside_the_period():
    peer = _Peer(
        ts_ms=np.array([5, 10, 15, 20, 25]),
        matrix=np.arange(10, dtype=np.float32).reshape(5, 2),
        change=np.array([1.0, 2.0, 3.0, 4.0, 5.0]),
        spread=np.full(5, 0.1),
        valid=np.array([True, True, False, True, True]),
        symbol_id=7,
    )
    x = np.zeros((2, 2), dtype=np.float32)
    stacked, change, ts, spread = _pooled(
        [peer], 3, x, np.array([0.5, 0.6]), np.array([10, 20]), np.array([0.2, 0.2])
    )
    # 期間は10から20まで。15は正解がなく、5と25は期間の外
    assert ts.tolist() == [10, 20, 10, 20]
    assert change.tolist() == [0.5, 0.6, 2.0, 4.0]
    assert stacked[:, -1].tolist() == [3.0, 3.0, 7.0, 7.0]
    assert stacked.shape == (4, 3)
    assert spread.tolist() == [0.2, 0.2, 0.1, 0.1]


# {
#   "責務": {"test_with_symbol_appends_the_id_column":
#     "予測の時に、特徴の最後へ銘柄の番号を足して元の模型へ渡すことを確かめる"},
#   "処理": ["向きと値幅の呼び出しの両方で、同じ列が渡る"],
#   "引数": {},
#   "戻り値": []
# }
def test_with_symbol_appends_the_id_column():
    seen = []

    class Inner:
        kind = "logistic"

        def probability_up(self, x):
            seen.append(x)
            return x[:, -1]

        def predict(self, x):
            seen.append(x)
            return x[:, -1], x[:, -1], x[:, -1]

    wrapped = WithSymbol(Inner(), 4)
    x = np.ones((3, 2), dtype=np.float32)
    assert wrapped.probability_up(x).tolist() == [4.0, 4.0, 4.0]
    assert wrapped.predict(x)[1].tolist() == [4.0, 4.0, 4.0]
    assert all(item.shape == (3, 3) for item in seen)
    assert wrapped.kind == "logistic"


# {
#   "責務": {"test_pooled_training_saves_a_usable_version":
#     "まとめて学んだ版が保存でき、他の銘柄の特徴の列を使わず、予測できることを確かめる"},
#   "処理": ["USD_JPYをEUR_JPYとまとめて学ぶ", "版の模型が番号つきで、特徴の列は他の銘柄の列なし"],
#   "引数": {"fx_db": "合成のFXの保存先", "tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_pooled_training_saves_a_usable_version(fx_db, tmp_path):
    config = small_config(pool_symbols=True)
    models = tmp_path / "models"
    with Store(fx_db) as store:
        records = train(
            store, config, models, symbol="USD_JPY", horizon_min=15, source="fxcm",
            methods=["logistic"], now_ms=_end_ms(), progress=lambda message: None,
        )  # fmt: skip
        series = load_series(store, "fxcm", "USD_JPY", 0, _end_ms())
    assert all(record["status"] == "ok" for record in records), records[0].get("reason")
    record = records[0]
    assert record["others"] == []
    assert record["pooled"] == ["EUR_JPY"]
    assert record["input"]["others"] == {}
    bundle, meta = load_model(models, record["version"])
    assert isinstance(bundle.direction, WithSymbol)
    # 銘柄の番号は名前順(EUR_JPYが0、USD_JPYが1)
    assert bundle.direction.symbol_id == 1
    assert meta["others"] == []
    features = build_features(series, step_min=5, others={})
    assert "ret_15_EUR_JPY" not in features.names
    prob = bundle.direction.probability_up(features.matrix[:5])
    low, mid, high = bundle.range.predict(features.matrix[:5])
    assert np.all((prob >= 0) & (prob <= 1))
    assert np.all(low <= high)


# {
#   "責務": {"test_default_does_not_pool":
#     "既定は従来どおり、他の銘柄の特徴の列を使い、まとめて学ばないことを確かめる"},
#   "引数": {"fx_db": "合成のFXの保存先", "tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_default_does_not_pool(fx_db, tmp_path):
    with Store(fx_db) as store:
        records = train(
            store, small_config(), tmp_path / "m", symbol="USD_JPY", horizon_min=15,
            source="fxcm", methods=["logistic"], now_ms=_end_ms(), progress=lambda message: None,
        )  # fmt: skip
    assert records[0]["others"] == ["EUR_JPY"]
    assert records[0]["pooled"] == []
    bundle, _ = load_model(tmp_path / "m", records[0]["version"])
    assert not isinstance(bundle.direction, WithSymbol)


# {
#   "責務": {"test_config_rejects_non_bool": "pool_symbolsが真偽値でない設定を断ることを確かめる"},
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_config_rejects_non_bool(tmp_path):
    from pipeline_data import REAL_CONFIG

    from fx_trader.predict.config import ConfigError, load_predict_config

    text = REAL_CONFIG.read_text(encoding="utf-8").replace(
        "pool_symbols = true", 'pool_symbols = "yes"', 1
    )
    path = tmp_path / "bad.toml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match="pool_symbols"):
        load_predict_config(path)


def _end_ms() -> int:
    from pipeline_data import END_MS

    return END_MS
