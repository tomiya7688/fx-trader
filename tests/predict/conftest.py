# {
#   "責務": {"conftest": "tests/predict の fixture だけを置く"},
#   "補足": [
#     "他の試験が import する補助(light_models、Trained)は predict_helpers.py に置きます",
#     "conftest から import すると、試験の指定の順で別の conftest が読まれて失敗するためです"
#   ]
# }
import shutil

import pytest
from pipeline_data import END_MS, make_fx_db, small_config
from predict_helpers import Trained, light_models

from fx_trader.storage import Store


# {
#   "責務": {"light_training": "テストの間だけ、学習を軽くする"},
#   "処理": ["軽くする範囲でテストを実行する"],
#   "引数": {},
#   "戻り値": []
# }
@pytest.fixture
def light_training():
    with light_models():
        yield


# {
#   "責務": {"fx_template": "テスト全体で1回だけ、合成のFXの足の保存先を作る"},
#   "処理": ["保存先を作る"],
#   "引数": {"tmp_path_factory": "一時フォルダの作成"},
#   "戻り値": {"path": "保存先のファイル。テストは書き換えない"}
# }
@pytest.fixture(scope="session")
def fx_template(tmp_path_factory):
    path = tmp_path_factory.mktemp("fx") / "fx.sqlite3"
    make_fx_db(path)
    return path


# {
#   "責務": {"fx_db": "合成のFXの足の保存先の、テストごとの写しを返す"},
#   "処理": ["テストの一時フォルダに写す"],
#   "引数": {"fx_template": "共有の保存先", "tmp_path": "テストの一時フォルダ"},
#   "戻り値": {"path": "書き換えてよい写し"}
# }
@pytest.fixture
def fx_db(fx_template, tmp_path):
    path = tmp_path / "fx.sqlite3"
    shutil.copy(fx_template, path)
    return path


# {
#   "責務": {"trained_once": "テスト全体で1回だけ、合成の価格で学習する"},
#   "処理": ["足の保存先を写す", "学習する"],
#   "引数": {"fx_template": "共有の保存先", "tmp_path_factory": "一時フォルダの作成"},
#   "戻り値": {"trained": "学習の結果。テストは書き換えない"}
# }
@pytest.fixture(scope="session")
def trained_once(fx_template, tmp_path_factory):
    from fx_trader.predict.evaluate import train

    root = tmp_path_factory.mktemp("trained")
    db, saved = root / "fx.sqlite3", root / "models"
    shutil.copy(fx_template, db)
    with light_models(), Store(db) as store:
        records = train(
            store,
            small_config(),
            saved,
            symbol="USD_JPY",
            horizon_min=15,
            source="fxcm",
            methods=["logistic"],
            now_ms=END_MS,
            progress=lambda message: None,
        )
    return Trained(db, saved, records)


# {
#   "責務": {"trained": "学習の結果の、テストごとの写しを返す"},
#   "処理": ["保存先と模型を、テストの一時フォルダに写す"],
#   "引数": {"trained_once": "共有の学習の結果", "tmp_path": "テストの一時フォルダ"},
#   "戻り値": {"trained": "書き換えてよい写し"}
# }
@pytest.fixture
def trained(trained_once, tmp_path):
    db, saved = tmp_path / "data" / "fx.sqlite3", tmp_path / "data" / "models"
    db.parent.mkdir()
    shutil.copy(trained_once.db, db)
    shutil.copytree(trained_once.models, saved)
    return Trained(db, saved, trained_once.records)
