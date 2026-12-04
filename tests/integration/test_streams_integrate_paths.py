"""流れの統合の測定が、別のフォルダの測り直しで古い行列や正本を使わないことの検査。"""

import importlib.util
from pathlib import Path

_PATH = Path(__file__).resolve().parents[2] / "scripts" / "research" / "streams_integrate.py"
_SPEC = importlib.util.spec_from_file_location("streams_integrate", _PATH)
script = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(script)


# {
#   "責務": {"test_matrix_cache_follows_inputs": "控えの名前が入力で変わることの検査"},
#   "引数": {"tmp_path": "一時の場所"},
#   "戻り値": []
# }
def test_matrix_cache_follows_inputs(tmp_path):
    first = tmp_path / "a"
    second = tmp_path / "b"
    for folder in (first, second):
        folder.mkdir()
        (folder / "x.csv").write_text("stream,day,pnl_bp\ns,1,1\n", encoding="utf-8")
    before = script.matrix_cache(first, 200)
    assert script.matrix_cache(second, 200) != before
    assert script.matrix_cache(first, 60) != before
    # 出力の表は流れではないので、控えの名前を変えない
    (first / "integration_daily.csv").write_text("day,A\n1,0\n", encoding="utf-8")
    assert script.matrix_cache(first, 200) == before
    (first / "x.csv").write_text("stream,day,pnl_bp\ns,1,2222\n", encoding="utf-8")
    assert script.matrix_cache(first, 200) != before


# {
#   "責務": {"test_output_stays_with_input_folder": "損益表が入力のフォルダに出ることの検査"},
#   "引数": {"tmp_path": "一時の場所"},
#   "戻り値": []
# }
def test_output_stays_with_input_folder(tmp_path):
    assert script.output_csv(tmp_path, 0.0) == tmp_path / "integration_daily.csv"
    assert script.output_csv(tmp_path, 2.0) == tmp_path / "integration_daily_cost2.csv"
    clean = script.output_csv(tmp_path, 0.0, "clean")
    assert clean == tmp_path / "pool_clean" / "integration_daily.csv"
