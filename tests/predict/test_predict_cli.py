import json
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pipeline_data import DAY_MS, END_MS, HOLDOUT_MS, REAL_CONFIG

from fx_trader.cli import build_parser, main
from fx_trader.models import MINUTE_MS
from fx_trader.predict import evaluate
from fx_trader.predict.decision import DECISIONS
from fx_trader.predict.models import METHODS
from fx_trader.storage import Store

pytestmark = pytest.mark.usefixtures("light_training")

DEFAULT = Path(__file__).resolve().parents[2] / "config" / "default.toml"


# {
#   "責務": {"Workspace": "コマンドのテストに使う、一時の設定と保存先を保持する"},
#   "フィールド": {"db": "保存先のファイル", "options": "全部のコマンドに付ける引数"},
#   "処理": ["コマンドを実行する"]
# }
class Workspace:
    # {
    #   "責務": {"__init__": "一時フォルダに設定を作る"},
    #   "処理": [
    #     "保存先を一時フォルダにした設定を作る",
    #     "短い日数で分割できる予測の設定を作る。8日の足では作れないので、特徴の群は空にする"
    #   ],
    #   "引数": {"root": "一時フォルダ"},
    #   "戻り値": [],
    #   "副作用": {"ファイル": "2つの設定を書く"}
    # }
    def __init__(self, root):
        self.db = root / "data" / "fx.sqlite3"
        self.db.parent.mkdir(exist_ok=True)
        text = DEFAULT.read_text(encoding="utf-8")
        config = root / "config.toml"
        config.write_text(
            text.replace('"data/fx_trader.sqlite3"', json.dumps(self.db.as_posix())),
            encoding="utf-8",
        )
        text = REAL_CONFIG.read_text(encoding="utf-8")
        for old, new in (
            ("train_days = 365", "train_days = 2"),
            ("calibrate_days = 30", "calibrate_days = 1"),
            ("test_days = 30", "test_days = 1"),
            ("holdout_days = 90", "holdout_days = 2"),
            (
                'feature_groups = ["trend", "levels", "round", "events"]',
                "feature_groups = []",
            ),
        ):
            assert old in text
            text = text.replace(old, new)
        predict = root / "predict.toml"
        predict.write_text(text, encoding="utf-8")
        self.options = ["--config", str(config), "--predict-config", str(predict)]

    # {
    #   "責務": {"run": "指定の時刻でコマンドを実行する"},
    #   "処理": ["共通の引数を付けて実行する"],
    #   "引数": {"arguments": "コマンドと引数", "now_ms": "現在の時刻"},
    #   "戻り値": {"code": "終了コード"}
    # }
    def run(self, *arguments, now_ms=END_MS):
        return main([*self.options, *arguments], now_ms=now_ms)

    # {
    #   "責務": {"trials": "記録した試行を返す"},
    #   "処理": ["保存先を開いて読む"],
    #   "引数": {},
    #   "戻り値": {"records": "試行の一覧"}
    # }
    def trials(self):
        with Store(self.db) as store:
            return store.trials()


# {
#   "責務": {"train_arguments": "学習のコマンドの引数を作る"},
#   "処理": ["引数を並べる"],
#   "引数": {"symbol": "テストで受け取る値"},
#   "戻り値": {"result": "コマンドと引数"}
# }
def train_arguments(symbol="USD_JPY"):
    return (
        "train",
        "--symbol",
        symbol,
        "--horizon",
        "15",
        "--source",
        "fxcm",
        "--method",
        "logistic",
    )


def test_train_command(tmp_path, fx_db, capsys):
    workspace = Workspace(tmp_path)
    shutil.copy(fx_db, workspace.db)
    assert workspace.run(*train_arguments()) == 0
    output = capsys.readouterr().out
    records = workspace.trials()
    assert [record["decision"] for record in records] == list(DECISIONS)
    assert "分割 1/" in output
    # 組ごとに1行、手法、方式、取引数、損益の合計、勝ちの日の割合、採用を表示する
    lines = [line for line in output.splitlines() if line.startswith("logistic ")]
    assert len(lines) == 3
    for record, line in zip(records, lines, strict=True):
        assert record["status"] == "ok"
        assert record["version"] in output
        assert (workspace.db.parent / "models" / record["version"] / "meta.json").is_file()
        results = record["results"]
        ratio = results["daily"]["win_day_ratio"]
        assert line.startswith(f"logistic {record['decision']} ")
        assert f"取引 {results['trades']['count']}件" in line
        assert f"{results['trades']['total_pnl_rate']:+.4%}" in line
        assert f"勝ちの日 {ratio:.1%}" in line
        assert ("採用 する" if record["adopted"] else "採用 しない") in line


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, list(METHODS)),
        ("all", list(METHODS)),
        ("logistic", ["logistic"]),
        ("boosting,ensemble", ["boosting", "ensemble"]),
        (" mlp , logistic ", ["mlp", "logistic"]),
    ],
)
def test_train_method_option(value, expected):
    from fx_trader.cli import build_parser

    arguments = ["train", "--symbol", "USD_JPY", "--horizon", "15", "--source", "fxcm"]
    if value is not None:
        arguments += ["--method", value]
    assert build_parser().parse_args(arguments).method == expected


@pytest.mark.parametrize("value", ["unknown", "logistic,unknown", "", "logistic,,boosting"])
def test_train_method_option_rejects_unknown(value, capsys):
    from fx_trader.cli import build_parser

    arguments = ["train", "--symbol", "USD_JPY", "--horizon", "15", "--source", "fxcm"]
    with pytest.raises(SystemExit):
        build_parser().parse_args([*arguments, "--method", value])
    assert "手法" in capsys.readouterr().err


# {
#   "責務": {"test_train_feature_groups_option": "特徴の群の指定が、群の一覧になることを確かめる"},
#   "処理": ["引数を解析して値を比べる"],
#   "引数": {"value": "指定。Noneは指定なし", "expected": "期待する値"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None),
        ("none", ()),
        ("trend", ("trend",)),
        (" events , levels ", ("levels", "events")),
    ],
)
def test_train_feature_groups_option(value, expected):
    from fx_trader.cli import build_parser

    arguments = ["train", "--symbol", "USD_JPY", "--horizon", "15", "--source", "fxcm"]
    if value is not None:
        arguments += ["--feature-groups", value]
    assert build_parser().parse_args(arguments).feature_groups == expected


# {
#   "責務": {
#     "test_train_feature_groups_option_rejects_unknown":
#       "知らない群、空、重複の指定を断ることを確かめる"
#   },
#   "処理": ["引数の解析が失敗して、理由が出ることを調べる"],
#   "引数": {"value": "指定", "capsys": "出力の取得"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    "value", ["unknown", "trend,unknown", "", "trend,,levels", "trend,trend", "none,trend"]
)
def test_train_feature_groups_option_rejects_unknown(value, capsys):
    from fx_trader.cli import build_parser

    arguments = ["train", "--symbol", "USD_JPY", "--horizon", "15", "--source", "fxcm"]
    with pytest.raises(SystemExit):
        build_parser().parse_args([*arguments, "--feature-groups", value])
    assert "特徴の群" in capsys.readouterr().err


# {
#   "責務": {
#     "test_train_feature_groups_override_the_config":
#       "コマンドの特徴の群の指定が、設定より優先して版と試行に残ることを確かめる"
#   },
#   "処理": ["設定の群と違う指定で学習し、版の情報と試行を調べる"],
#   "引数": {
#     "tmp_path": "一時フォルダ", "fx_db": "合成の足の保存先", "configured": "設定の群",
#     "option": "コマンドの指定", "groups": "期待する群", "added": "期待する群の列"
#   },
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("configured", "option", "groups", "added"),
    [
        ("[]", "events", ["events"], ["nfp_day"]),
        ('["events"]', "none", [], []),
        ('["events"]', None, ["events"], ["nfp_day"]),
    ],
)
def test_train_feature_groups_override_the_config(
    tmp_path, fx_db, configured, option, groups, added
):
    workspace = Workspace(tmp_path)
    shutil.copy(fx_db, workspace.db)
    predict = tmp_path / "predict.toml"
    text = predict.read_text(encoding="utf-8")
    text = text.replace("feature_groups = []", f"feature_groups = {configured}")
    predict.write_text(text, encoding="utf-8")
    extra = () if option is None else ("--feature-groups", option)
    assert workspace.run(*train_arguments(), *extra) == 0
    record = workspace.trials()[0]
    assert record["config"]["feature_groups"] == groups
    assert record["feature_groups"] == groups
    path = workspace.db.parent / "models" / record["version"] / "meta.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    assert meta["feature_groups"] == groups
    assert [name for name in meta["features"] if name == "nfp_day"] == added


def test_failed_train_command(tmp_path, fx_db, capsys):
    workspace = Workspace(tmp_path)
    shutil.copy(fx_db, workspace.db)
    assert workspace.run(*train_arguments("GBP_JPY")) == 1
    assert "足がありません" in capsys.readouterr().err
    assert [item["status"] for item in workspace.trials()] == ["failed"]


def test_train_without_predict_config(tmp_path, capsys):
    workspace = Workspace(tmp_path)
    (tmp_path / "predict.toml").unlink()
    assert workspace.run(*train_arguments()) == 1
    assert "設定を読めません" in capsys.readouterr().err


def test_default_predict_config_path():
    from fx_trader.cli import build_parser

    args = build_parser().parse_args(["report"])
    assert args.predict_config == Path("config/predict.toml")


def test_predict_command(trained, tmp_path, capsys):
    workspace = Workspace(tmp_path)
    version = trained.record["version"]
    assert workspace.run("predict", "--version", version) == 0
    prediction = json.loads(capsys.readouterr().out)
    assert prediction["ts_ms"] == END_MS
    assert set(prediction) == {
        "ts_ms",
        "direction",
        "confidence",
        "expected",
        "low",
        "high",
        "range_confidence",
        "decision",
        "ev_direction_size",
        "ev_change",
        "cost",
        "entry",
        "weight",
    }
    assert prediction["decision"] == "direction_size"
    assert prediction["cost"] > 0
    assert prediction["entry"] in (-1, 0, 1)
    assert workspace.run("predict", "--version", version, now_ms=END_MS + 10 * MINUTE_MS) == 1
    assert "予測できません" in capsys.readouterr().err
    assert workspace.run("predict", "--version", "none") == 1
    assert capsys.readouterr().err
    assert len(workspace.trials()) == 3


def test_final_check_once(trained, tmp_path, capsys):
    workspace = Workspace(tmp_path)
    version = trained.record["version"]
    assert workspace.run("final-check", "--version", version) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["kind"] == "final_check"
    assert shown["results"] == workspace.trials()[-1]["results"]
    assert workspace.run("final-check", "--version", version) == 1
    assert "最終確認に使えない" in capsys.readouterr().err
    assert len(workspace.trials()) == 4


def test_freeze_and_forward_check(trained, tmp_path, capsys):
    workspace = Workspace(tmp_path)
    version = trained.record["version"]
    # 境目の次の日の0時(UTC)から確かめる
    since = datetime.fromtimestamp(HOLDOUT_MS // DAY_MS * 86_400 + 86_400, UTC).date().isoformat()
    frozen_at = HOLDOUT_MS - DAY_MS
    arguments = ("freeze-version", "--version", version, "--since", since)
    assert workspace.run(*arguments, now_ms=frozen_at) == 0
    assert json.loads(capsys.readouterr().out)["min_trades"] == 250
    assert workspace.run(*arguments, now_ms=frozen_at) == 1
    assert "固定済み" in capsys.readouterr().err
    assert workspace.run("forward-check", "--version", version) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["status"] == "pending", shown
    assert "passed" not in shown
    assert workspace.run("forward-check", "--version", "none") == 1
    assert "固定していません" in capsys.readouterr().err
    assert [item["kind"] for item in workspace.trials()].count("forward_check") == 0


def test_final_check_unsaved_result_is_shown(trained, tmp_path, capsys, monkeypatch):
    workspace = Workspace(tmp_path)

    # {
    #   "責務": {"fail": "呼ばれたら失敗する"},
    #   "処理": ["例外を出す"],
    #   "引数": {"self": "差し替え先の対象", "record": "テストで受け取る値"},
    #   "戻り値": []
    # }
    def fail(self, record):
        raise OSError("database is locked")

    monkeypatch.setattr(Store, "save_trial", fail)
    assert workspace.run("final-check", "--version", trained.record["version"]) == 1
    captured = capsys.readouterr()
    assert "database is locked" in captured.err
    [record] = json.loads(captured.out)
    assert record["results"]["trades"]["count"] > 0


def test_final_check_rejected(trained, tmp_path, capsys):
    workspace = Workspace(tmp_path)
    assert workspace.run("final-check", "--version", "none") == 1
    assert "最終確認を実行できません" in capsys.readouterr().err
    assert len(workspace.trials()) == 3


def test_report_command(trained, tmp_path, capsys):
    workspace = Workspace(tmp_path)
    now_ms = int(datetime(2026, 3, 20, 3, 0, tzinfo=UTC).timestamp() * 1000)
    assert workspace.run("report", now_ms=now_ms) == 0
    path = workspace.db.parent / "reports" / "predict-20260320.html"
    assert trained.record["version"] in path.read_text(encoding="utf-8")
    assert str(path) in capsys.readouterr().out


def test_cli_does_not_load_models_for_other_commands():
    # 記録の長時間の実行で、模型のライブラリのメモリを使わない
    code = "import sys, fx_trader.cli; print('sklearn' in sys.modules, 'numpy' in sys.modules)"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.split() == ["False", "False"]


# {
#   "責務": {
#     "test_train_unsaved_record_is_shown":
#       "保存できない学習の試行をコマンドが表示することを確かめる"
#   },
#   "処理": ["記録を失敗させて学習し、終了コードと出力を調べる"],
#   "引数": {
#     "tmp_path": "テストの一時フォルダ",
#     "fx_db": "合成のFXの足の保存先",
#     "capsys": "出力の取得",
#     "monkeypatch": "差し替えの道具"
#   },
#   "戻り値": []
# }
def test_train_unsaved_record_is_shown(tmp_path, fx_db, capsys, monkeypatch):
    workspace = Workspace(tmp_path)
    shutil.copy(fx_db, workspace.db)

    # {
    #   "責務": {"fail": "呼ばれたら失敗する"},
    #   "処理": ["例外を出す"],
    #   "引数": {"self": "差し替え先の対象", "record": "テストで受け取る値"},
    #   "戻り値": []
    # }
    def fail(self, record):
        raise OSError("database is locked")

    monkeypatch.setattr(Store, "save_trial", fail)
    assert workspace.run(*train_arguments()) == 1
    captured = capsys.readouterr()
    assert "database is locked" in captured.err
    # 進み具合の行の後に、保存できなかった全部の試行の内容をJSONで表示する
    records = json.loads(captured.out[captured.out.index("\n[\n") :])
    assert [record["decision"] for record in records] == list(DECISIONS)
    for record in records:
        assert record["version"] in captured.err
        assert (workspace.db.parent / "models" / record["version"] / "meta.json").is_file()
    assert sum(record["results"]["trades"]["count"] for record in records) > 0


# {
#   "責務": {
#     "test_train_command_shows_other_methods_when_tcn_fails":
#       "tcnだけが失敗した学習で、他の組を表示して終了コード1になることを確かめる"
#   },
#   "処理": ["tcnの学習を失敗させてコマンドを実行する", "表示と終了コードと版を調べる"],
#   "引数": {
#     "tmp_path": "テストの一時フォルダ", "fx_db": "合成のFXの足の保存先",
#     "capsys": "出力の取得", "monkeypatch": "差し替えの道具"
#   },
#   "戻り値": []
# }
def test_train_command_shows_other_methods_when_tcn_fails(tmp_path, fx_db, capsys, monkeypatch):
    workspace = Workspace(tmp_path)
    shutil.copy(fx_db, workspace.db)

    # {
    #   "責務": {"fail": "tcnの学習を失敗させる"},
    #   "処理": ["例外を出す"],
    #   "引数": {"args": "使わない", "kwargs": "使わない"},
    #   "戻り値": [],
    #   "エラー": {"RuntimeError": "常に"}
    # }
    def fail(*args, **kwargs):
        raise RuntimeError("テストの失敗")

    monkeypatch.setattr(evaluate, "fit_sequence", fail)
    assert workspace.run(*train_arguments()[:-1], "logistic,tcn") == 1
    captured = capsys.readouterr()
    lines = [line for line in captured.out.splitlines() if line.startswith("logistic ")]
    assert len(lines) == len(DECISIONS)
    assert "学習に失敗しました: tcn:" in captured.err
    assert "テストの失敗" in captured.err
    records = workspace.trials()
    assert [record["status"] for record in records] == ["ok"] * 3 + ["failed"]
    for record, line in zip(records[:3], lines, strict=True):
        assert record["version"] in line
        assert (workspace.db.parent / "models" / record["version"] / "meta.json").is_file()


def test_train_feature_groups_option_overrides_config(tmp_path, fx_db):
    workspace = Workspace(tmp_path)
    shutil.copy(fx_db, workspace.db)
    arguments = (*train_arguments(), "--feature-groups", "session,events")
    assert workspace.run(*arguments) == 0
    for record in workspace.trials():
        assert record["config"]["feature_groups"] == ["session", "events"]
        meta = json.loads(
            (workspace.db.parent / "models" / record["version"] / "meta.json").read_text(
                encoding="utf-8"
            )
        )
        assert meta["feature_groups"] == ["session", "events"]
        assert meta["features"][-7:] == [
            "sess_tokyo",
            "sess_europe",
            "sess_us",
            "to_fixing",
            "gotobi",
            "month_end",
            "nfp_day",
        ]


@pytest.mark.parametrize("value", ["nope", "trend,trend", "trend,", ""])
def test_train_rejects_bad_feature_groups(tmp_path, capsys, value):
    with pytest.raises(SystemExit):
        build_parser().parse_args([*train_arguments(), "--feature-groups", value])
    assert "特徴の群" in capsys.readouterr().err


def test_train_feature_groups_none_means_no_groups():
    args = build_parser().parse_args([*train_arguments(), "--feature-groups", "none"])
    assert args.feature_groups == ()
