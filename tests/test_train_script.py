"""学習の起動スクリプト(scripts/train-all.ps1)の確認。"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PWSH = shutil.which("pwsh")

# 学習の代わりに、受け取った引数を1行で出す
_FAKE_MAIN = "import json, sys\nprint(json.dumps(sys.argv[1:]))\n"


# {
#   "責務": "仮の学習コマンドを持つ作業フォルダを作る",
#   "処理": "起動スクリプトと仮想環境の起動役を写し、引数を出力するfx_traderを置く",
#   "引数": ["root: 作る先"],
#   "戻り値": ["写した起動スクリプトのパス"]
# }
def _fake_project(root: Path) -> Path:
    scripts = root / "scripts"
    scripts.mkdir(parents=True)
    shutil.copy(ROOT / "scripts" / "train-all.ps1", scripts)
    venv = Path(sys.prefix)
    (root / ".venv" / "Scripts").mkdir(parents=True)
    shutil.copy(venv / "pyvenv.cfg", root / ".venv")
    shutil.copy(venv / "Scripts" / "python.exe", root / ".venv" / "Scripts")
    package = root / "fx_trader"
    package.mkdir()
    (package / "__main__.py").write_text(_FAKE_MAIN, encoding="utf-8")
    return scripts / "train-all.ps1"


# {
#   "責務": "手法の指定が学習コマンドへ1つの引数で渡ることを確かめる",
#   "処理": "仮の学習で起動し、記録された引数を調べる",
#   "引数": ["tmp_path: 作業フォルダ", "method: -Methodの指定", "expected: 学習へ渡る値"],
#   "戻り値": []
# }
@pytest.mark.skipif(PWSH is None or sys.platform != "win32", reason="Windowsのpwshが必要")
@pytest.mark.parametrize(
    ("method", "expected"),
    [("all", "all"), ("logistic,boosting", "logistic,boosting")],
)
def test_train_all_passes_methods_as_one_argument(tmp_path, method, expected):
    script = _fake_project(tmp_path)

    done = subprocess.run(
        [PWSH, "-NoProfile", "-Command", f"& '{script}' -Symbol USD_JPY -Method {method}"],
        capture_output=True,
        timeout=60,
    )

    assert done.returncode == 0, done.stderr.decode("utf-8", errors="replace")
    name = f"train-gmo_fx-USD_JPY-15-{expected.replace(',', '+')}"
    out = (tmp_path / "data" / "logs" / f"{name}.out.log").read_text(encoding="utf-8")
    assert json.loads(out) == [
        "train",
        "--symbol",
        "USD_JPY",
        "--horizon",
        "15",
        "--source",
        "gmo_fx",
        "--method",
        expected,
    ]


# {
#   "責務": {
#     "test_train_all_trains_each_long_horizon":
#       "240と1440の指定が、時間幅ごとに1回の学習になることを確かめる"
#   },
#   "処理": ["仮の学習で、pwshの命令とファイルの両方の呼び方で起動し、引数を調べる"],
#   "引数": {"tmp_path": "作業フォルダ", "as_file": "Trueならpwsh -Fileで起動する"},
#   "戻り値": []
# }
@pytest.mark.skipif(PWSH is None or sys.platform != "win32", reason="Windowsのpwshが必要")
@pytest.mark.parametrize("as_file", [False, True])
def test_train_all_trains_each_long_horizon(tmp_path, as_file):
    script = _fake_project(tmp_path)
    options = ["-Symbol", "USD_JPY", "-Horizon", "240,1440", "-Method", "logistic"]
    if as_file:
        command = [PWSH, "-NoProfile", "-File", str(script), *options]
    else:
        command = [PWSH, "-NoProfile", "-Command", f"& '{script}' {' '.join(options)}"]

    done = subprocess.run(command, capture_output=True, timeout=60)

    assert done.returncode == 0, done.stderr.decode("utf-8", errors="replace")
    logs = tmp_path / "data" / "logs"
    trained = {
        path.name: json.loads(path.read_text(encoding="utf-8"))[4]
        for path in logs.glob("*.out.log")
    }
    assert trained == {
        "train-gmo_fx-USD_JPY-240-logistic.out.log": "240",
        "train-gmo_fx-USD_JPY-1440-logistic.out.log": "1440",
    }


# {
#   "責務": {
#     "test_train_queued_registers_horizons_as_a_list":
#       "pwsh -Fileの時間幅の指定が、分けた値のまま学習の起動に渡ることを確かめる"
#   },
#   "処理": ["共通キューを、受け取った命令を書き出す仮のスクリプトに差し替えて起動する"],
#   "引数": {"tmp_path": "作業フォルダ"},
#   "戻り値": []
# }
@pytest.mark.skipif(PWSH is None or sys.platform != "win32", reason="Windowsのpwshが必要")
def test_train_queued_registers_horizons_as_a_list(tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    # 本物の共通キューには登録しない
    queue = tmp_path / "queue.ps1"
    queue.write_text(
        "param($Resource, $Project, $WorkDir, $Priority, $Command)\n"
        "Set-Content -Path (Join-Path $WorkDir 'command.txt') -Value $Command\n"
        "exit 0\n",
        encoding="utf-8",
    )
    text = (ROOT / "scripts" / "train-queued.ps1").read_text(encoding="utf-8-sig")
    real = 'Join-Path $root "../small_projects/shared-queue/Invoke-SharedQueue.ps1"'
    assert real in text
    script = scripts / "train-queued.ps1"
    script.write_text(text.replace(real, f'"{queue.as_posix()}"'), encoding="utf-8-sig")

    done = subprocess.run(
        [PWSH, "-NoProfile", "-File", str(script), "-Horizon", "240,1440"],
        capture_output=True,
        timeout=60,
    )

    assert done.returncode == 0, done.stderr.decode("utf-8", errors="replace")
    command = (tmp_path / "command.txt").read_text(encoding="utf-8-sig")
    assert "-Horizon 240,1440 " in command
