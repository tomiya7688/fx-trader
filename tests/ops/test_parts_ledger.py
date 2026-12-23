"""部品と案の台帳の検査(scripts/ops/check_parts_ledger.py)の試験。

小さな偽のリポジトリで、台帳の欠け・存在しない行・偽の接続・分類の欠けが非0になることを確かめ、
実リポジトリでは終了コード0になることを確かめる。
"""

import importlib.util
import subprocess
import sys
import textwrap
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CHECKER = REPO / "scripts" / "ops" / "check_parts_ledger.py"


# {
#   "責務": "検査スクリプトを名前付きモジュールとして読み込む。",
#   "処理": "importlib でファイルから読み、モジュールオブジェクトを返す。",
#   "引数": "[]",
#   "戻り値": "モジュールオブジェクト"
# }
def _load_checker():
    spec = importlib.util.spec_from_file_location("check_parts_ledger", CHECKER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CHK = _load_checker()


# {
#   "責務": "試験用のファイルを作る(親フォルダも作る)。",
#   "処理": "親を作成し、本文を UTF-8 で書く。",
#   "引数": "path(Path) 作成先, text(str) 本文",
#   "戻り値": "[]"
# }
def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text), encoding="utf-8")


# {
#   "責務": "偽のリポジトリ(src・物差し・取引器・案・台帳)を作る。",
#   "処理": "既定の最小構成を書き、extra_files で上書き・追加する。",
#   "引数": "tmp(Path) 作成先, ledger(str) 台帳の本文, extra_files(dict) 追加のファイル",
#   "戻り値": "リポジトリのルート(Path)"
# }
def _mini_repo(tmp: Path, ledger: str, extra_files: dict[str, str] | None = None) -> Path:
    files = {
        "src/fx_trader/__init__.py": "",
        "src/fx_trader/ensemble.py": "VALUE = 1\n",
        "src/fx_trader/helper.py": "VALUE = 2\n",
        "src/fx_trader/trading/__init__.py": "",
        "src/fx_trader/trading/trader.py": "from fx_trader import ensemble\n",
        "scripts/research/scoreboard_run.py": "from fx_trader import ensemble\n",
        "config/ideas/x.toml": '[[idea]]\nid = "A1"\nname = "案"\nstatus = "未再検討"\n',
        "config/parts_ledger.toml": ledger,
    }
    files.update(extra_files or {})
    for rel, text in files.items():
        _write(tmp / rel, text)
    return tmp


FULL_LEDGER = """
[roots]
predict = ["scripts/research/scoreboard_run.py"]
trade = ["src/fx_trader/trading/trader.py"]

[[part]]
path = "src/fx_trader/__init__.py"
kind = "道具"
state = "土台で接続不要"
basis = "パッケージの入口"

[[part]]
path = "src/fx_trader/ensemble.py"
kind = "予想"
state = "予想に接続"
basis = "物差しから到達"

[[part]]
path = "src/fx_trader/helper.py"
kind = "道具"
state = "未接続"
basis = "どこからも呼ばれない"

[[part]]
path = "src/fx_trader/trading/__init__.py"
kind = "道具"
state = "土台で接続不要"
basis = "パッケージの入口"

[[part]]
path = "src/fx_trader/trading/trader.py"
kind = "取引"
state = "取引に接続"
basis = "取引器の入口"

[[part]]
path = "scripts/research/scoreboard_run.py"
kind = "予想"
state = "予想に接続"
basis = "物差しの実行口"

[[part]]
path = "config/ideas/x.toml#A1"
kind = "特徴"
state = "未接続"
basis = "未再検討"
"""


# {
#   "責務": "検査スクリプトを別プロセスで実行し、終了コードを得る。",
#   "処理": "sys.executable で --root を付けて起動する。",
#   "引数": "root(Path) 検査するリポジトリ, args(str) 追加の引数",
#   "戻り値": "subprocess.CompletedProcess(終了コードを含む)"
# }
def _run(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(CHECKER), "--root", str(root), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


# {
#   "責務": "完全な台帳の偽リポジトリは終了コード0になる。",
#   "処理": "pytest が引数を渡して実行し、終了コードまたは出力を確かめる",
#   "引数": "pytest のフィクスチャ",
#   "戻り値": "[]"
# }
def test_complete_mini_repo_passes(tmp_path):
    root = _mini_repo(tmp_path, FULL_LEDGER)
    assert _run(root).returncode == 0


# {
#   "責務": "(a) 台帳にないモジュールがあると非0で終了する。",
#   "処理": "pytest が引数を渡して実行し、終了コードまたは出力を確かめる",
#   "引数": "pytest のフィクスチャ",
#   "戻り値": "[]"
# }
def test_missing_module_in_ledger_fails(tmp_path):
    ledger = FULL_LEDGER.replace(
        '[[part]]\npath = "src/fx_trader/helper.py"', '[[part]]\npath = "src/fx_trader/zz_none.py"'
    )
    root = _mini_repo(tmp_path, ledger, {"src/fx_trader/zz_none.py": ""})
    # helper.py は台帳から消えているので、(a)で検出される
    assert _run(root).returncode != 0


# {
#   "責務": "(b) 台帳にあるがファイルがない行があると非0で終了する。",
#   "処理": "pytest が引数を渡して実行し、終了コードまたは出力を確かめる",
#   "引数": "pytest のフィクスチャ",
#   "戻り値": "[]"
# }
def test_ledger_row_without_file_fails(tmp_path):
    ledger = (
        FULL_LEDGER
        + '\n[[part]]\npath = "src/fx_trader/gone.py"\n'
        + 'kind = "道具"\nstate = "未接続"\nbasis = "x"\n'
    )
    root = _mini_repo(tmp_path, ledger)
    assert _run(root).returncode != 0


# {
#   "責務": "(c) 「予想に接続」と書いた行が物差しから import で到達できないと非0で終了する。",
#   "処理": "pytest が引数を渡して実行し、終了コードまたは出力を確かめる",
#   "引数": "pytest のフィクスチャ",
#   "戻り値": "[]"
# }
def test_false_connection_fails(tmp_path):
    ledger = FULL_LEDGER.replace(
        '[[part]]\npath = "src/fx_trader/helper.py"\nkind = "道具"\nstate = "未接続"',
        '[[part]]\npath = "src/fx_trader/helper.py"\nkind = "道具"\nstate = "予想に接続"',
    )
    root = _mini_repo(tmp_path, ledger)
    assert _run(root).returncode != 0


# {
#   "責務": "測って不採用の行に分類(verdict)などの必須項目がないと非0で終了する。",
#   "処理": "pytest が引数を渡して実行し、終了コードまたは出力を確かめる",
#   "引数": "pytest のフィクスチャ",
#   "戻り値": "[]"
# }
def test_rejected_idea_without_verdict_fails(tmp_path):
    ledger = FULL_LEDGER.replace(
        'state = "未接続"\nbasis = "未再検討"', 'state = "測って不採用"\nbasis = "不採用"'
    )
    root = _mini_repo(tmp_path, ledger)
    assert _run(root).returncode != 0


# {
#   "責務": "必須項目と分類が揃った測って不採用の行は通る。",
#   "処理": "pytest が引数を渡して実行し、終了コードまたは出力を確かめる",
#   "引数": "pytest のフィクスチャ",
#   "戻り値": "[]"
# }
def test_rejected_idea_with_full_fields_passes(tmp_path):
    fields = """
verdict = "分からない"
reasons = []
measure_needed = "件数の記録を取る"
n_samples = "記録なし"
period = "記録なし"
symbols_bars = "記録なし"
configs = "記録なし"
regimes_split = "記録なし"
control = "記録なし"
cost_stage = "記録なし"
ci_upper = "記録なし"
remeasured = "記録なし"
record = "config/ideas/x.toml"
"""
    ledger = FULL_LEDGER.replace(
        'state = "未接続"\nbasis = "未再検討"', 'state = "測って不採用"\nbasis = "不採用"' + fields
    )
    root = _mini_repo(tmp_path, ledger)
    assert _run(root).returncode == 0


# {
#   "責務": "「効果が小さいと示せた」なのに区間の上限が記録なしなら非0で終了する。",
#   "処理": "pytest が引数を渡して実行し、終了コードまたは出力を確かめる",
#   "引数": "pytest のフィクスチャ",
#   "戻り値": "[]"
# }
def test_small_effect_requires_upper_bound(tmp_path):
    fields = """
verdict = "判定済み"
reasons = ["効果が小さい"]
evidence = "区間 0.1〜0.5bp"
measure_needed = ""
n_samples = "100"
period = "2020"
symbols_bars = "USD_JPY 1時間足"
configs = "1通り"
regimes_split = "はい"
control = "はい"
cost_stage = "費用の後"
ci_upper = "記録なし"
remeasured = "いいえ"
record = "docs/verification/x.md"
"""
    ledger = FULL_LEDGER.replace(
        'state = "未接続"\nbasis = "未再検討"', 'state = "測って不採用"\nbasis = "不採用"' + fields
    )
    root = _mini_repo(tmp_path, ledger)
    assert _run(root).returncode != 0


# {
#   "責務": "--report は状態ごとの件数と3分類の件数を出す。",
#   "処理": "pytest が引数を渡して実行し、終了コードまたは出力を確かめる",
#   "引数": "pytest のフィクスチャ",
#   "戻り値": "[]"
# }
def test_report_prints_counts(tmp_path):
    root = _mini_repo(tmp_path, FULL_LEDGER)
    result = _run(root, "--report")
    assert result.returncode == 0
    assert "予想に接続" in result.stdout
    assert "理由 効果が小さい" in result.stdout
    assert "未接続の一覧" in result.stdout


# {
#   "責務": "実リポジトリの台帳は終了コード0になる。",
#   "処理": "pytest が引数を渡して実行し、終了コードまたは出力を確かめる",
#   "引数": "pytest のフィクスチャ",
#   "戻り値": "[]"
# }
def test_real_repository_passes():
    assert _run(REPO).returncode == 0


# {
#   "責務": "理由つきの判定で、区間の上限が記録なしなら非0になることを確かめる",
#   "処理": "判定済みで理由が効果が小さいのに ci_upper を記録なしにした偽の行を検査して、非0を見る",
#   "引数": "tmp_path",
#   "戻り値": "[]"
# }
def test_reason_without_evidence_fails(tmp_path):
    fields = """
verdict = "判定済み"
reasons = ["関係ない"]
n_samples = "100"
period = "2020"
symbols_bars = "USD_JPY 1時間足"
configs = "1通り"
regimes_split = "記録なし"
control = "はい"
cost_stage = "費用の後"
ci_upper = "記録なし"
remeasured = "いいえ"
record = "docs/verification/x.md"
"""
    ledger = FULL_LEDGER.replace(
        'state = "未接続"\nbasis = "未再検討"', 'state = "測って不採用"\nbasis = "不採用"' + fields
    )
    root = _mini_repo(tmp_path, ledger)
    assert _run(root).returncode != 0
