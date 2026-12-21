"""段階Aの実行口の引数のテスト。--execute は実行しない。"""

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "research" / "accuracy_stage_a_run.py"


# {
#   "責務": {"_load": "実行口のスクリプトを名前を付けて読み込む(実行はしない)"},
#   "処理": ["ファイルのパスからモジュールを作って読み込む"],
#   "引数": [],
#   "戻り値": {"module": "読み込んだモジュール"}
# }
def _load():
    spec = importlib.util.spec_from_file_location("accuracy_stage_a_run", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# {
#   "責務": {"test_pred_dir_defaults_to_none_and_is_read": "保存先の既定がNoneで、--pred-dirが読めること"},
#   "処理": ["引数なしで保存先がNone", "--pred-dir を渡すとその値になる", "他の既定値は変わらない"],
#   "引数": [],
#   "戻り値": []
# }
def test_pred_dir_defaults_to_none_and_is_read():
    ap = _load().build_parser()
    a = ap.parse_args([])
    assert a.pred_dir is None and a.execute is False
    assert a.out == "results/prediction_accuracy/stage_a.json"
    b = ap.parse_args(["--pred-dir", "results/prediction_accuracy/preds"])
    assert b.pred_dir == "results/prediction_accuracy/preds"


# {
#   "責務": {"test_default_pred_dir_for_execute_is_f_drive": "実行時の既定の保存先がFドライブで、コンパクト保存であること"},
#   "処理": ["定数が F:/fx_trader/data/stage_a_preds", "--execute の保存先はFドライブ既定"],
#   "引数": [],
#   "戻り値": []
# }
def test_default_pred_dir_for_execute_is_f_drive():
    m = _load()
    assert m.DEFAULT_PRED_DIR == "F:/fx_trader/data/stage_a_preds"
    assert m.resolve_pred_dir(None) == m.DEFAULT_PRED_DIR
    assert m.resolve_pred_dir("x/y") == "x/y"
