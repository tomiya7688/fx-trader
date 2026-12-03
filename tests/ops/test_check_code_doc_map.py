"""コード対応表の検査(scripts/ops/check_code_doc_map.py)のテスト。"""

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "ops" / "check_code_doc_map.py"
spec = importlib.util.spec_from_file_location("ccdm", SCRIPT)
ccdm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ccdm)

TABLE = """\
| ソース | 役割 | 設計書 | 検証記録 | テスト |
| --- | --- | --- | --- | --- |
| `src/fx_trader/a.py` | 例 | [設計](features/x.md) | | `tests/test_a.py` |
| `src/fx_trader/pkg/` | 例 | | | |
"""


def _tree(tmp_path: Path) -> Path:
    (tmp_path / "src/fx_trader/pkg").mkdir(parents=True)
    (tmp_path / "src/fx_trader/a.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "src/fx_trader/b.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "docs/features").mkdir(parents=True)
    (tmp_path / "docs/features/x.md").write_text("# x\n", encoding="utf-8")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_a.py").write_text("", encoding="utf-8")
    return tmp_path


def test_parse_rows_skips_header_and_separator():
    rows = ccdm.parse_rows(TABLE)
    assert [r[0] for r in rows] == ["`src/fx_trader/a.py`", "`src/fx_trader/pkg/`"]


def test_check_reports_unlisted_top_level_and_no_missing(tmp_path):
    root = _tree(tmp_path)
    missing, unlisted = ccdm.check_map(TABLE, root)
    assert missing == []
    assert unlisted == ["src/fx_trader/b.py"]  # b.py だけが表に無い


def test_check_reports_missing_paths(tmp_path):
    root = _tree(tmp_path)
    (root / "tests/test_a.py").unlink()
    missing, _ = ccdm.check_map(TABLE, root)
    assert "tests/test_a.py" in missing


def test_guess_docs_finds_mentioning_document():
    docs = [("features/x.md", "実装は src/fx_trader/a.py にあります"), ("features/y.md", "無関係")]
    assert "x" in ccdm.guess_docs("src/fx_trader/a.py", docs)
    assert ccdm.guess_docs("src/fx_trader/zzz.py", docs) == ""
