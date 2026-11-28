import os
import shutil
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import pytest
from pipeline_data import END_MS, make_fx_db, small_config
from threadpoolctl import threadpool_limits

from fx_trader.predict import models
from fx_trader.storage import Store

# テストはCPUで実行し、GPUを使わない。PyTorchを読み込む前に、子のプロセスも含めて隠す
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

# テストの値幅と方向の模型の、木を足す回数
_TEST_ITERATIONS = 10
# テストの木の組の、木の数
_TEST_TREES = 10
# テストの小さなニューラルネットの、学習の周回の数
_TEST_EPOCHS = 10


# {
#   "責務": {"light_models": "合成の価格の学習を軽くする"},
#   "処理": [
#     "勾配ブースティングの回数、木の組の木の数、ニューラルネットの周回を減らす",
#     "行が少ない学習で、並列の計算の待ちが長くならないように、1つのスレッドにする"
#   ],
#   "引数": {},
#   "戻り値": {"context": "範囲の中だけ軽くする"}
# }
@contextmanager
def light_models():
    with pytest.MonkeyPatch.context() as patch, threadpool_limits(limits=1):
        for name in ("HistGradientBoostingClassifier", "HistGradientBoostingRegressor"):
            patch.setattr(models, name, partial(getattr(models, name), max_iter=_TEST_ITERATIONS))
        patch.setitem(models._FOREST_SETTINGS, "n_estimators", _TEST_TREES)
        patch.setitem(models._MLP_SETTINGS, "max_iter", _TEST_EPOCHS)
        yield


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
#   "責務": {"Trained": "合成のFXの価格で学習した結果の置き場所と記録を保持する"},
#   "フィールド": {
#     "db": "保存先のファイル", "models": "模型の保存先",
#     "records": "学習の試行の内容。方式の順", "record": "最初の方式の試行の内容"
#   }
# }
@dataclass(frozen=True)
class Trained:
    db: Path
    models: Path
    records: list[dict]

    # {
    #   "責務": {"record": "最初の方式の試行の内容を返す"},
    #   "処理": ["一覧の先頭を返す"],
    #   "引数": {},
    #   "戻り値": {"record": "試行の内容"}
    # }
    @property
    def record(self) -> dict:
        return self.records[0]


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
