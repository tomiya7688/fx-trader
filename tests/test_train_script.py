"""学習の起動スクリプト(scripts/train-all.ps1)の確認。"""

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PWSH = shutil.which("pwsh")

# 学習の代わりに、受け取った引数を1行で出す
_FAKE_MAIN = "import json, sys\nprint(json.dumps(sys.argv[1:]))\n"
# 試験用の仮想環境の場所。_base_venv が1回だけ作って入れる
_VENV: Path | None = None


# {
#    "責務": {
#      "_no_queue_home": "試験の子プロセスへ利用者のSHARED_QUEUE_HOMEが渡らないようにする"
#    },
#    "処理": [
#      "環境変数SHARED_QUEUE_HOMEを試験の間だけ消し、偽のキューだけを使わせる"
#    ],
#    "引数": {
#      "monkeypatch": "環境変数を試験の間だけ変える道具"
#    },
#    "戻り値": []
# }
@pytest.fixture(autouse=True)
def _no_queue_home(monkeypatch):
    monkeypatch.delenv("SHARED_QUEUE_HOME", raising=False)


# {
#    "責務": {
#      "_base_venv": "試験の全体で1回だけ、pipなしの仮想環境を作る"
#    },
#    "処理": [
#      "tmp_path_factoryの下にvenvを作り、_fake_projectが写す場所として覚える"
#    ],
#    "引数": {
#      "tmp_path_factory": "試験用の一時フォルダの作成役"
#    },
#    "戻り値": {
#      "venv": "作った仮想環境のパス（Windows以外ではNone）"
#    }
# }
@pytest.fixture(scope="session", autouse=True)
def _base_venv(tmp_path_factory):
    global _VENV
    if sys.platform != "win32":
        # 試験の起動役は Windows の Scripts/python.exe を前提にするため、他のOSでは作らない
        yield None
        return
    venv = tmp_path_factory.mktemp("venv") / "venv"
    subprocess.run(
        [sys.executable, "-m", "venv", "--without-pip", str(venv)], check=True, timeout=120
    )
    _VENV = venv
    yield venv
    _VENV = None


# {
#    "責務": {
#      "_fake_project": "仮の学習コマンドを持つ作業フォルダを作る"
#    },
#    "処理": "起動スクリプトと仮想環境の起動役を写し、引数を出力するfx_traderを置く",
#    "引数": {
#      "root": "作る先"
#    },
#    "戻り値": [
#      "写した起動スクリプトのパス"
#    ]
# }
def _fake_project(root: Path) -> Path:
    scripts = root / "scripts"
    scripts.mkdir(parents=True)
    shutil.copy(ROOT / "scripts" / "train-all.ps1", scripts)
    # 実行中のPythonが仮想環境とは限らないため、試験用の仮想環境から写す
    venv = _VENV
    (root / ".venv" / "Scripts").mkdir(parents=True)
    shutil.copy(venv / "pyvenv.cfg", root / ".venv")
    shutil.copy(venv / "Scripts" / "python.exe", root / ".venv" / "Scripts")
    package = root / "fx_trader"
    package.mkdir()
    (package / "__main__.py").write_text(_FAKE_MAIN, encoding="utf-8")
    return scripts / "train-all.ps1"


# {
#    "責務": {
#      "_fake_queued": "仮の共通キューに登録する、起動スクリプトの写しを作る"
#    },
#    "処理": [
#      "受け取った命令を書き出す仮のキューを作り、本物の共通キューには登録しない",
#      "起動スクリプトのキューの場所を、仮のキューに差し替えて写す"
#    ],
#    "引数": {
#      "root": "作る先"
#    },
#    "戻り値": {
#      "script": "写した起動スクリプトのパス"
#    }
# }
def _fake_queued(root: Path) -> Path:
    scripts = root / "scripts"
    scripts.mkdir()
    queue = root / "queue.ps1"
    queue.write_text(
        "param($Resource, $Project, $WorkDir, $Priority, $Command)\n"
        "Set-Content -Path (Join-Path $WorkDir 'command.txt') -Value $Command\n"
        "$given = 'registry'\n"
        "if ($PSBoundParameters.ContainsKey('Priority')) { $given = $Priority }\n"
        "Set-Content -Path (Join-Path $WorkDir 'priority.txt') -Value $given\n"
        "exit 0\n",
        encoding="utf-8",
    )
    text = (ROOT / "scripts" / "train-queued.ps1").read_text(encoding="utf-8-sig")
    assert re.search(r"^\$queue = .*$", text, flags=re.M)
    script = scripts / "train-queued.ps1"
    text = re.sub(r"^\$queue = .*$", lambda _: f'$queue = "{queue.as_posix()}"', text, flags=re.M)
    script.write_text(text, encoding="utf-8-sig")
    return script


# {
#    "責務": "手法の指定が学習コマンドへ1つの引数で渡ることを確かめる",
#    "処理": "仮の学習で起動し、記録された引数を調べる",
#    "引数": {
#      "tmp_path": "作業フォルダ",
#      "method": "-Methodの指定",
#      "expected": "学習へ渡る値"
#    },
#    "戻り値": []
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
#    "責務": {
#      "test_train_all_trains_each_long_horizon":
#        "240、1440、1日後の11440の指定が、時間幅ごとに1回の学習になることを確かめる"
#    },
#    "処理": [
#      "仮の学習で、pwshの命令とファイルの両方の呼び方で起動し、引数を調べる"
#    ],
#    "引数": {
#      "tmp_path": "作業フォルダ",
#      "as_file": "Trueならpwsh -Fileで起動する"
#    },
#    "戻り値": []
# }
@pytest.mark.skipif(PWSH is None or sys.platform != "win32", reason="Windowsのpwshが必要")
@pytest.mark.parametrize("as_file", [False, True])
def test_train_all_trains_each_long_horizon(tmp_path, as_file):
    script = _fake_project(tmp_path)
    options = ["-Symbol", "USD_JPY", "-Horizon", "240,1440,11440", "-Method", "logistic"]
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
        "train-gmo_fx-USD_JPY-11440-logistic.out.log": "11440",
    }


# {
#    "責務": {
#      "test_train_all_passes_feature_groups":
#        "特徴の群の指定が学習コマンドへ1つの引数で渡り、記録の名前に入ることを確かめる"
#    },
#    "処理": [
#      "仮の学習で、pwshの命令とファイルの両方の呼び方で起動し、引数を調べる"
#    ],
#    "引数": {
#      "tmp_path": "作業フォルダ",
#      "as_file": "Trueならpwsh -Fileで起動する",
#      "groups": "-FeatureGroupsの指定",
#      "expected": "学習へ渡る値"
#    },
#    "戻り値": []
# }
@pytest.mark.skipif(PWSH is None or sys.platform != "win32", reason="Windowsのpwshが必要")
@pytest.mark.parametrize("as_file", [False, True])
@pytest.mark.parametrize(
    ("groups", "expected"), [("none", "none"), ("trend,levels", "trend,levels")]
)
def test_train_all_passes_feature_groups(tmp_path, as_file, groups, expected):
    script = _fake_project(tmp_path)
    options = ["-Symbol", "USD_JPY", "-Method", "logistic", "-FeatureGroups", groups]
    if as_file:
        command = [PWSH, "-NoProfile", "-File", str(script), *options]
    else:
        command = [PWSH, "-NoProfile", "-Command", f"& '{script}' {' '.join(options)}"]

    done = subprocess.run(command, capture_output=True, timeout=60)

    assert done.returncode == 0, done.stderr.decode("utf-8", errors="replace")
    # 群の違う実行の記録が、上書きされないように名前を分ける
    name = f"train-gmo_fx-USD_JPY-15-logistic-{expected.replace(',', '+')}"
    out = (tmp_path / "data" / "logs" / f"{name}.out.log").read_text(encoding="utf-8")
    assert json.loads(out)[-2:] == ["--feature-groups", expected]


# {
#    "責務": {
#      "test_train_queued_passes_feature_groups":
#        "共通キューに登録する命令に、指定した場合だけ特徴の群が入ることを確かめる"
#    },
#    "処理": [
#      "仮の共通キューに差し替えて起動し、登録した命令を調べる"
#    ],
#    "引数": {
#      "tmp_path": "作業フォルダ",
#      "options": "追加の指定",
#      "expected": "命令の末尾"
#    },
#    "戻り値": []
# }
@pytest.mark.skipif(PWSH is None or sys.platform != "win32", reason="Windowsのpwshが必要")
@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ([], "-Method all"),
        (["-FeatureGroups", "none"], "-Method all -FeatureGroups none"),
        (["-FeatureGroups", "trend,round"], "-Method all -FeatureGroups trend,round"),
    ],
)
def test_train_queued_passes_feature_groups(tmp_path, options, expected):
    script = _fake_queued(tmp_path)

    done = subprocess.run(
        [PWSH, "-NoProfile", "-File", str(script), *options], capture_output=True, timeout=60
    )

    assert done.returncode == 0, done.stderr.decode("utf-8", errors="replace")
    command = (tmp_path / "command.txt").read_text(encoding="utf-8-sig")
    assert command.strip().endswith(expected)


# {
#    "責務": {
#      "test_train_queued_registers_horizons_as_a_list":
#        "pwsh -Fileの時間幅の指定が、分けた値のまま学習の起動に渡ることを確かめる"
#    },
#    "処理": [
#      "共通キューを、受け取った命令を書き出す仮のスクリプトに差し替えて起動する"
#    ],
#    "引数": {
#      "tmp_path": "作業フォルダ"
#    },
#    "戻り値": []
# }
@pytest.mark.skipif(PWSH is None or sys.platform != "win32", reason="Windowsのpwshが必要")
def test_train_queued_registers_horizons_as_a_list(tmp_path):
    script = _fake_queued(tmp_path)

    done = subprocess.run(
        [PWSH, "-NoProfile", "-File", str(script), "-Horizon", "240,1440"],
        capture_output=True,
        timeout=60,
    )

    assert done.returncode == 0, done.stderr.decode("utf-8", errors="replace")
    command = (tmp_path / "command.txt").read_text(encoding="utf-8-sig")
    assert "-Horizon 240,1440 " in command


# {
#    "責務": {
#      "test_queued_priority_comes_from_the_registry":
#        "優先度の指定がなければ共通キューの標準に任せ、指定した場合だけ渡すことを確かめる"
#    },
#    "処理": [
#      "仮の共通キューで起動して、受け取った優先度を調べる"
#    ],
#    "引数": {
#      "tmp_path": "作業フォルダ",
#      "options": "追加の指定",
#      "expected": "受け取る値"
#    },
#    "戻り値": []
# }
@pytest.mark.skipif(PWSH is None or sys.platform != "win32", reason="Windowsのpwshが必要")
@pytest.mark.parametrize(
    ("options", "expected"),
    [([], "registry"), (["-Priority", "7"], "7")],
)
def test_queued_priority_comes_from_the_registry(tmp_path, options, expected):
    script = _fake_queued(tmp_path)

    done = subprocess.run(
        [PWSH, "-NoProfile", "-File", str(script), "-Symbol", "USD_JPY", *options],
        capture_output=True,
        timeout=60,
    )

    assert done.returncode == 0, done.stderr.decode("utf-8", errors="replace")
    assert (tmp_path / "priority.txt").read_text(encoding="utf-8-sig").strip() == expected


# 週1回の学習し直しの起動スクリプトの、本物の呼び出し先の書き方
_REAL_TRAIN = 'Join-Path $PSScriptRoot "train-queued.ps1"'
_RETRAIN_OPTIONS = ["-Source", "gmo_fx", "-Symbol", "USD_JPY,EUR_JPY", "-Horizon", "60,240"]
_NEEDS_PWSH = pytest.mark.skipif(
    PWSH is None or sys.platform != "win32", reason="Windowsのpwshが必要"
)


# {
#    "責務": {
#      "_fake_retrain": "偽の学習と偽の共通キューを呼ぶ、学習し直しのスクリプトの写しを作る"
#    },
#    "処理": [
#      "受け取った引数を書き出して指定の終了コードを返す、偽の学習のスクリプトを作る",
#      "受け取った命令を追記する偽の共通キューを作り、本物には登録しない",
#      "学習し直しのスクリプトの呼び出し先を、偽のものに差し替えて写す"
#    ],
#    "引数": {
#      "root": "作る先",
#      "train_code": "偽の学習の終了コード",
#      "queue_code": "偽のキューの終了コード"
#    },
#    "戻り値": {
#      "script": "写したスクリプトのパス"
#    }
# }
def _fake_retrain(root: Path, train_code: int = 0, queue_code: int = 0) -> Path:
    scripts = root / "scripts"
    scripts.mkdir()
    train = root / "train.ps1"
    train.write_text(
        "Set-Content -Path (Join-Path $PSScriptRoot 'train.txt') -Value ($args -join ' ')\n"
        f"exit {train_code}\n",
        encoding="utf-8",
    )
    queue = root / "queue.ps1"
    queue.write_text(
        "param($Resource, $Project, $WorkDir, $Priority, $Command)\n"
        "Add-Content -Path (Join-Path $PSScriptRoot 'queue.txt') -Value \"$Resource|$Command\"\n"
        f"exit {queue_code}\n",
        encoding="utf-8",
    )
    text = (ROOT / "scripts" / "retrain-weekly.ps1").read_text(encoding="utf-8-sig")
    assert _REAL_TRAIN in text and re.search(r"^\$queue = .*$", text, flags=re.M)
    text = text.replace(_REAL_TRAIN, f'"{train.as_posix()}"')
    text = re.sub(r"^\$queue = .*$", lambda _: f'$queue = "{queue.as_posix()}"', text, flags=re.M)
    script = scripts / "retrain-weekly.ps1"
    script.write_text(text, encoding="utf-8-sig")
    return script


# {
#    "責務": {
#      "test_retrain_script_stops_on_failure":
#        "学習の失敗と待ちの期限切れで、組み合わせの選び直しを登録しないことを確かめる"
#    },
#    "処理": [
#      "偽の学習の終了コードを変えて起動し、終了コードとキューへの登録を調べる"
#    ],
#    "引数": {
#      "tmp_path": "作業フォルダ",
#      "code": "偽の学習の終了コード"
#    },
#    "戻り値": []
# }
@_NEEDS_PWSH
@pytest.mark.parametrize("code", [1, 124])
def test_retrain_script_stops_on_failure(tmp_path, code):
    script = _fake_retrain(tmp_path, train_code=code)

    done = subprocess.run(
        [PWSH, "-NoProfile", "-File", str(script), *_RETRAIN_OPTIONS],
        capture_output=True,
        timeout=60,
    )

    assert done.returncode == code, done.stderr.decode("utf-8", errors="replace")
    assert (tmp_path / "train.txt").exists()
    assert not (tmp_path / "queue.txt").exists()


# {
#    "責務": {
#      "test_retrain_script_registers_portfolio_once":
#        "学習が成功した場合だけ、組み合わせの選び直しを共通キューに1回登録することを確かめる"
#    },
#    "処理": [
#      "偽の学習を成功にして起動し、学習に渡した指定と、登録した命令を調べる",
#      "選び直しの待ちの期限切れは、再投入せずに終了コードを返すことを調べる"
#    ],
#    "引数": {
#      "tmp_path": "作業フォルダ",
#      "queue_code": "偽のキューの終了コード",
#      "options": "追加の指定"
#    },
#    "戻り値": []
# }
@_NEEDS_PWSH
@pytest.mark.parametrize(
    ("queue_code", "options"), [(0, []), (124, ["-Priority", "7", "-Method", "logistic"])]
)
def test_retrain_script_registers_portfolio_once(tmp_path, queue_code, options):
    script = _fake_retrain(tmp_path, queue_code=queue_code)

    done = subprocess.run(
        [PWSH, "-NoProfile", "-File", str(script), *_RETRAIN_OPTIONS, *options],
        capture_output=True,
        timeout=60,
    )

    assert done.returncode == queue_code, done.stderr.decode("utf-8", errors="replace")
    trained = (tmp_path / "train.txt").read_text(encoding="utf-8-sig")
    assert "-Symbol USD_JPY,EUR_JPY" in trained and "-Horizon 60,240" in trained
    assert "-Source gmo_fx" in trained
    assert ("-Priority 7" in trained) == bool(options)
    assert ("-Method logistic" if options else "-Method all") in trained
    (line,) = (tmp_path / "queue.txt").read_text(encoding="utf-8-sig").splitlines()
    resource, command = line.split("|", 1)
    assert resource == "gpu-training"
    assert command.endswith("-m fx_trader portfolio --source gmo_fx")


# {
#    "責務": {
#      "test_train_queued_keeps_the_timeout_code":
#        "学習の待ちの期限切れを、終了コード124のまま返すことを確かめる"
#    },
#    "処理": [
#      "偽の共通キューの終了コードを変えて、起動スクリプトの終了コードを調べる"
#    ],
#    "引数": {
#      "tmp_path": "作業フォルダ",
#      "code": "偽のキューの終了コード",
#      "expected": "終了コード"
#    },
#    "戻り値": []
# }
@_NEEDS_PWSH
@pytest.mark.parametrize(("code", "expected"), [(124, 124), (3, 1)])
def test_train_queued_keeps_the_timeout_code(tmp_path, code, expected):
    script = _fake_queued(tmp_path)
    queue = tmp_path / "queue.ps1"
    text = queue.read_text(encoding="utf-8").replace("exit 0", f"exit {code}")
    queue.write_text(text, encoding="utf-8")

    done = subprocess.run(
        [PWSH, "-NoProfile", "-File", str(script), "-Symbol", "USD_JPY,EUR_JPY"],
        capture_output=True,
        timeout=60,
    )

    assert done.returncode == expected


# {
#    "責務": {
#      "test_retrain_scripts_parse_in_windows_powershell":
#        "スクリプトの先頭にBOMがあり、Windows PowerShell 5.1で構文解析できることを確かめる"
#    },
#    "処理": [
#      "先頭の3バイトを調べ、powershell.exeの構文解析の誤りの数を調べる"
#    ],
#    "引数": {
#      "name": "スクリプトの名前"
#    },
#    "戻り値": []
# }
@pytest.mark.skipif(
    shutil.which("powershell") is None or sys.platform != "win32", reason="Windows PowerShellが必要"
)
@pytest.mark.parametrize("name", ["retrain-weekly.ps1", "register-retrain.ps1", "train-queued.ps1"])
def test_retrain_scripts_parse_in_windows_powershell(name):
    path = ROOT / "scripts" / name
    assert path.read_bytes()[:3] == b"\xef\xbb\xbf"
    command = (
        "$errors = $null; $null = [System.Management.Automation.Language.Parser]::ParseFile("
        f"'{path}', [ref]$null, [ref]$errors); exit $errors.Count"
    )
    done = subprocess.run(
        [shutil.which("powershell"), "-NoProfile", "-Command", command],
        capture_output=True,
        timeout=60,
    )
    assert done.returncode == 0


# {
#    "責務": {
#      "_register_wrapper": "偽のタスクの命令で、登録のスクリプトの写しを呼ぶ包みを作る"
#    },
#    "処理": [
#      "写しのタスクの命令の名前を偽の関数の名前に変え、本物のタスクを登録しない",
#      "偽の関数は受け取った値を記録のファイルに追記する"
#    ],
#    "引数": {
#      "root": "作る先",
#      "call": "写しに渡す引数の文字列"
#    },
#    "戻り値": [
#      "包みのパス",
#      "記録のファイルのパス"
#    ]
# }
def _register_wrapper(root: Path, call: str) -> tuple[Path, Path]:
    text = (ROOT / "scripts" / "register-retrain.ps1").read_text(encoding="utf-8-sig")
    assert "ScheduledTask" in text
    fake = text.replace("ScheduledTask", "FakeTask")
    assert "ScheduledTask" not in fake
    scripts = root / "scripts"
    scripts.mkdir(exist_ok=True)
    copy = scripts / "register-retrain.ps1"
    copy.write_text(fake, encoding="utf-8-sig")
    log = root / "log.txt"
    log.write_text("", encoding="utf-8")
    wrapper = root / "wrapper.ps1"
    wrapper.write_text(
        f"$log = '{log.as_posix()}'\n"
        "function Write-Log($text) { Add-Content -Path $log -Value $text }\n"
        'function New-FakeTaskTrigger { Write-Log "trigger $($args -join \' \')"; "trigger" }\n'
        'function New-FakeTaskAction { Write-Log "action $($args -join \' \')"; "action" }\n'
        'function New-FakeTaskPrincipal { "principal" }\n'
        'function New-FakeTaskSettingsSet { Write-Log "settings $($args -join \' \')"; "s" }\n'
        "function Register-FakeTask { Write-Log \"register $($args -join ' ')\" }\n"
        'function Get-FakeTask { "found" }\n'
        "function Unregister-FakeTask { Write-Log \"unregister $($args -join ' ')\" }\n"
        f"& '{copy.as_posix()}' {call}\n"
        "exit $LASTEXITCODE\n",
        encoding="utf-8-sig",
    )
    return wrapper, log


# {
#    "責務": {
#      "test_register_retrain_registers_saturday_noon":
#        "登録のスクリプトが、土曜12時の1つのタスクを、指定の引数で作ることを確かめる"
#    },
#    "処理": [
#      "偽のタスクの命令で登録し、時刻、命令、設定、名前を調べる",
#      "解除と、対象の指定がない場合も調べる"
#    ],
#    "引数": {
#      "tmp_path": "作業フォルダ"
#    },
#    "戻り値": []
# }
@_NEEDS_PWSH
def test_register_retrain_registers_saturday_noon(tmp_path):
    call = "-Source gmo_fx -Symbol USD_JPY,EUR_JPY -Horizon 60,240"
    wrapper, log = _register_wrapper(tmp_path, call)
    done = subprocess.run(
        [PWSH, "-NoProfile", "-File", str(wrapper)], capture_output=True, timeout=60
    )
    assert done.returncode == 0, done.stderr.decode("utf-8", errors="replace")
    lines = log.read_text(encoding="utf-8").splitlines()
    trigger = next(line for line in lines if line.startswith("trigger"))
    assert "-Weekly" in trigger and "Saturday" in trigger and "12:00" in trigger
    action = next(line for line in lines if line.startswith("action"))
    assert "retrain-weekly.ps1" in action
    assert "-Source gmo_fx -Symbol USD_JPY,EUR_JPY -Horizon 60,240" in action
    # 優先度はタスクに固定せず、共通キューの標準に任せる
    assert "Priority" not in action
    script = ROOT / "scripts" / "register-retrain.ps1"
    assert "Priority" not in script.read_text(encoding="utf-8-sig")
    settings = next(line for line in lines if line.startswith("settings"))
    assert "RestartCount" not in settings
    register = next(line for line in lines if line.startswith("register"))
    assert "fx_trader-retrain" in register

    wrapper, log = _register_wrapper(tmp_path, "-Remove")
    done = subprocess.run(
        [PWSH, "-NoProfile", "-File", str(wrapper)], capture_output=True, timeout=60
    )
    assert done.returncode == 0, done.stderr.decode("utf-8", errors="replace")
    (line,) = log.read_text(encoding="utf-8").splitlines()
    assert line.startswith("unregister") and "fx_trader-retrain" in line

    # 対象の指定が足りなければ登録しない
    wrapper, log = _register_wrapper(tmp_path, "-Source gmo_fx")
    done = subprocess.run(
        [PWSH, "-NoProfile", "-File", str(wrapper)], capture_output=True, timeout=60
    )
    assert done.returncode != 0
    assert "register" not in log.read_text(encoding="utf-8")


# {
#    "責務": {
#      "test_train_all_stops_and_exits_75_on_cooperative_preempt":
#        "協調中断の終了コード75を失敗にせず、そのまま返して後続の時間幅を止めることを確かめる"
#    },
#    "処理": [
#      "学習が75で終わる偽の学習を置き、2つの時間幅で起動して、終了コードと実行回数を調べる"
#    ],
#    "引数": {
#      "tmp_path": "作業フォルダ"
#    },
#    "戻り値": []
# }
@_NEEDS_PWSH
def test_train_all_stops_and_exits_75_on_cooperative_preempt(tmp_path):
    script = _fake_project(tmp_path)
    (tmp_path / "fx_trader" / "__main__.py").write_text(
        "import sys\nsys.exit(75)\n", encoding="utf-8"
    )

    done = subprocess.run(
        [PWSH, "-NoProfile", "-File", str(script), "-Symbol", "USD_JPY", "-Horizon", "15,240"],
        capture_output=True,
        timeout=60,
    )

    assert done.returncode == 75, done.stderr.decode("utf-8", errors="replace")
    logs = list((tmp_path / "data" / "logs").glob("*.out.log"))
    assert len(logs) == 1
