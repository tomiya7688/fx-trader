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
