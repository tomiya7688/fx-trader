"""1秒足の欠損の数え方と、台帳の合計を、一時フォルダの合成データで確かめます。"""

import datetime as dt
import importlib.util
import json
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "research" / "xlag_coverage.py"
SYMBOLS = [{"name": "BTC", "lead": "BTCUSDT", "follow": "BTC_JPY"}]


# {
#   "責務": {"load_script": "取得後の欠損を数えるスクリプトを、モジュールとして読み込む"},
#   "引数": {},
#   "戻り値": ["読み込んだモジュール"]
# }
def load_script():
    spec = importlib.util.spec_from_file_location("xlag_coverage", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# {
#   "責務": {"test_missing_files_lists_each_absent_day": "欠けた日だけ、元と銘柄つきで列挙"},
#   "引数": {"tmp_path": "作業フォルダ"},
#   "戻り値": []
# }
def test_missing_files_lists_each_absent_day(tmp_path):
    mod = load_script()
    for source, symbol in (("bn", "BTCUSDT"), ("gmo", "BTC_JPY")):
        folder = tmp_path / source / symbol
        folder.mkdir(parents=True)
        (folder / "2026-12-02.npz").write_bytes(b"")
    (tmp_path / "bn" / "BTCUSDT" / "2026-12-03.npz").write_bytes(b"")
    missing = mod.missing_files(tmp_path, SYMBOLS, dt.date(2026, 12, 2), dt.date(2026, 12, 3))
    assert missing == ["gmo/BTC_JPY/2026-12-03"]


# {
#   "責務": {"test_missing_files_is_empty_when_complete": "全部の日が揃えば欠損は0件"},
#   "引数": {"tmp_path": "作業フォルダ"},
#   "戻り値": []
# }
def test_missing_files_is_empty_when_complete(tmp_path):
    mod = load_script()
    for source, symbol in (("bn", "BTCUSDT"), ("gmo", "BTC_JPY")):
        folder = tmp_path / source / symbol
        folder.mkdir(parents=True)
        for day in ("2026-12-02", "2026-12-03"):
            (folder / f"{day}.npz").write_bytes(b"")
    assert mod.missing_files(tmp_path, SYMBOLS, dt.date(2026, 12, 2), dt.date(2026, 12, 3)) == []


# {
#   "責務": {"test_ledger_bytes_sums_all_lines": "台帳の bytes を全行足し、台帳が無ければ0を返す"},
#   "引数": {"tmp_path": "作業フォルダ"},
#   "戻り値": []
# }
def test_ledger_bytes_sums_all_lines(tmp_path):
    mod = load_script()
    assert mod.ledger_bytes(tmp_path) == 0
    rows = [{"day": "2026-12-02", "bytes": 1500}, {"day": "2026-12-03", "bytes": 2500}]
    (tmp_path / "ledger.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )
    assert mod.ledger_bytes(tmp_path) == 4000
