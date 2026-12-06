"""テスト全体の共通の準備です。"""

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

_GPU_TESTS = Path(__file__).parent / "gpu"
_TMP_ROOT = Path(__file__).parent.parent / ".pytest-tmp"
# 失敗した回の作業フォルダを残す秒数
_KEEP_S = 2 * 24 * 3600
_CRASH_PROBE = Path(__file__).parent.parent / "scripts" / "ops" / "exit_crash_probe.py"


# {
#   "責務": {"own_basetemp": "実行ごとに別の作業フォルダを決め、古い回のフォルダを片付ける"},
#   "処理": [
#     "古いrun-のフォルダだけを消す。他の名前のフォルダには触れない",
#     "親のフォルダを作り、時刻とプロセス番号を含む名前を返す"
#   ],
#   "引数": {"root": "作業フォルダの親", "pid": "プロセス番号", "now": "今の時刻の秒"},
#   "戻り値": {"path": "今回の作業フォルダ。pytestが作る"},
#   "副作用": ["rootを作り、2日より古いrun-のフォルダを消します"]
# }
def own_basetemp(root: Path, pid: int, now: float) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for old in root.glob("run-*"):
        stamp = old.name.split("-")[1]
        if stamp.isdigit() and now - int(stamp) > _KEEP_S:
            shutil.rmtree(old, ignore_errors=True)
    return root / f"run-{int(now)}-{pid}"


# {
#   "責務": {"pytest_configure": "作業フォルダを実行ごとに分け、必要な時以外はGPUを隠す"},
#   "処理": [
#     "--basetempの指定がなければ、実行ごとの作業フォルダを使う。同時の実行が互いに消さないため",
#     "環境変数FX_TRADER_TEST_GPUが1なら、隠さない(GPUの予約の中で実行する時)",
#     "指定の場所が全部tests/gpuの中でなければ、CUDAの装置を隠す",
#     "テストの収集より前に行う。収集の中でCUDAが始まると、後から隠せないため"
#   ],
#   "引数": {"config": "pytestの設定"},
#   "戻り値": [],
#   "副作用": ["環境変数CUDA_VISIBLE_DEVICESを書きます。子のプロセスにも効きます"]
# }
@pytest.hookimpl(tryfirst=True)
def pytest_configure(config) -> None:
    # 終了の監視は一番外の実行だけで使う。テストが起動する子のpytestには渡さない
    config._crash_probe = os.environ.pop("FX_TRADER_CRASH_PROBE", None)
    if config.option.basetemp is None:
        config.option.basetemp = str(own_basetemp(_TMP_ROOT, os.getpid(), time.time()))
        config._own_basetemp = Path(config.option.basetemp)
    if os.environ.get("FX_TRADER_TEST_GPU") == "1":
        return
    targets = [Path(arg.split("::")[0]).resolve() for arg in config.args]
    if not targets or not all(target.is_relative_to(_GPU_TESTS) for target in targets):
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"


# {
#   "責務": {"pytest_sessionfinish": "全部通った回の作業フォルダを消し、ディスクにためない"},
#   "引数": {"session": "実行の情報", "exitstatus": "終了コード"},
#   "戻り値": [],
#   "副作用": ["自分で決めた作業フォルダだけを消します"]
# }
def pytest_sessionfinish(session, exitstatus) -> None:
    own = getattr(session.config, "_own_basetemp", None)
    if own is not None and exitstatus == 0:
        shutil.rmtree(own, ignore_errors=True)


# {
#   "責務": {"pytest_unconfigure": "指定があれば、終了の直前に監視を付け、強制終了の場所を残す"},
#   "処理": ["全部合格の後にネイティブコードで落ちる原因を調べる。テストの実行中は付けない"],
#   "引数": {"config": "pytestの設定"},
#   "戻り値": [],
#   "副作用": ["監視の子プロセスを起動します。子はこのプロセスの終了と一緒に終わります"]
# }
@pytest.hookimpl(trylast=True)
def pytest_unconfigure(config) -> None:
    out = getattr(config, "_crash_probe", None)
    if not out or sys.platform != "win32":
        return
    probe = subprocess.Popen(
        [sys.executable, str(_CRASH_PROBE), str(os.getpid()), out],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    probe.stdout.readline()  # 付け終わるまで待つ。付けられなければ空行で先へ進む


# {
#   "責務": {"_qt_cleanup": "Qtの窓を使うテストごとに、作った窓とタイマーをその場で片付ける"},
#   "処理": [
#     "テストの後に、親のない窓を閉じて、遅延削除を実行する",
#     "プロセス終了時の解体順で落ちるのを避ける"
#   ],
#   "引数": [],
#   "戻り値": [],
#   "副作用": ["PySide6が読み込まれている時だけ、親のない窓を削除します"]
# }
@pytest.fixture(autouse=True)
def _qt_cleanup():
    yield
    if "PySide6.QtWidgets" not in sys.modules:
        return
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QApplication

    if QApplication.instance() is None:
        return
    for widget in QApplication.topLevelWidgets():
        widget.close()
        widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
