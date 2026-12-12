import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

_p = Path(__file__).resolve().parents[2] / "scripts" / "research" / "llm_judge_pilot.py"
_s = importlib.util.spec_from_file_location("llm_judge_pilot", _p)
lj = importlib.util.module_from_spec(_s)
_s.loader.exec_module(lj)


# {
#   "責務": {"_data": "テスト用の終値表とC3・C4の損益を作る"},
#   "引数": [],
#   "戻り値": {"t": "(終値表, C3, C4, 取引日)"}
# }
def _data():
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2022-01-03", periods=80)
    close = pd.DataFrame(
        {s: 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 80))) for s in ("SPY", "1321.T")},
        index=idx,
    )
    c3 = pd.Series(rng.normal(0, 50, 80), index=idx)
    c4 = pd.Series(rng.normal(0, 50, 80), index=idx)
    return close, c3, c4, idx


# {
#   "責務": {"test_input_uses_only_past": "対象日以降の価格と損益を変えても入力文が変わらない"},
#   "引数": [],
#   "戻り値": []
# }
def test_input_uses_only_past():
    close, c3, c4, idx = _data()
    day = idx[50]
    before = lj.build_input(day, close, c3, c4, idx)
    close2, c32, c42 = close.copy(), c3.copy(), c4.copy()
    close2.loc[idx >= day, :] *= 3.0  # 当日以降の価格を大きく変える
    c32.loc[idx >= idx[46]] += 999  # 5営業日前より後の損益(未確定分)を変える
    c42.loc[idx >= idx[46]] += 999
    assert lj.build_input(day, close2, c32, c42, idx) == before
    # 逆に過去の価格を変えれば入力は変わる(検査が空振りでないことの確認)
    close3 = close.copy()
    close3.loc[idx == idx[40], "SPY"] *= 1.5
    assert lj.build_input(day, close3, c3, c4, idx) != before


# {
#   "責務": {"test_parse_answer": "回答は見送り/実行の1語のときだけ採用し、それ以外はparse_errorにする"},
#   "引数": [],
#   "戻り値": []
# }
def test_parse_answer():
    assert lj.parse_answer("見送り\n荒れているため") == "見送り"
    assert lj.parse_answer("実行") == "実行"
    assert lj.parse_answer("「実行」。\n理由") == "実行"
    for bad in ("", None, "見送りません", "わかりません", "hold\n見送り", "見送り か 実行"):
        assert lj.parse_answer(bad) == "parse_error"


# {
#   "責務": {"test_command_args": "コマンドに--tools と空文字が並び、--bareを含まない"},
#   "引数": [],
#   "戻り値": []
# }
def test_command_args():
    cmd = lj.build_command("指示", "入力")
    i = cmd.index("--tools")
    assert cmd[i + 1] == ""
    assert "--bare" not in cmd
    assert cmd[0] == "claude" and "-p" in cmd
