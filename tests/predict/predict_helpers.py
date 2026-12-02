# {
#   "責務": {
#     "predict_helpers": "tests/predict の試験が共有する補助(学習を軽くする範囲、結果の型)を置く"
#   },
#   "補足": [
#     "conftest.py から import すると、試験の指定の順で別の階層の conftest が読まれて失敗します",
#     "そのため、名前の重ならないこのモジュールに置きます",
#     "conftest.py は fixture だけを持ち、補助はここから import します"
#   ]
# }
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import pytest
from threadpoolctl import threadpool_limits

from fx_trader.predict import models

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
