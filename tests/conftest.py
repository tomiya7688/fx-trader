"""テスト全体の共通の準備です。"""

import os
from pathlib import Path

_GPU_TESTS = Path(__file__).parent / "gpu"


# {
#   "責務": {"pytest_configure": "GPUのテストだけを指定した時以外は、GPUを隠す"},
#   "処理": [
#     "指定の場所が全部tests/gpuの中でなければ、CUDAの装置を隠す",
#     "テストの収集より前に行う。収集の中でCUDAが始まると、後から隠せないため"
#   ],
#   "引数": {"config": "pytestの設定"},
#   "戻り値": [],
#   "副作用": ["環境変数CUDA_VISIBLE_DEVICESを書きます。子のプロセスにも効きます"]
# }
def pytest_configure(config) -> None:
    targets = [Path(arg.split("::")[0]).resolve() for arg in config.args]
    if not targets or not all(target.is_relative_to(_GPU_TESTS) for target in targets):
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
