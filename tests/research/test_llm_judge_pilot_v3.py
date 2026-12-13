import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

_p = Path(__file__).resolve().parents[2] / "scripts" / "research" / "llm_judge_pilot_v3.py"
_s = importlib.util.spec_from_file_location("llm_judge_pilot_v3", _p)
lj = importlib.util.module_from_spec(_s)
_s.loader.exec_module(lj)

N = 120
DAYS = pd.bdate_range("2022-01-03", periods=N)


# {
#   "責務": {"_toy": "検査用の合成データ(終値表・C3/C4の損益・C3信号・C4信号)を作る"},
#   "引数": [],
#   "戻り値": {"t": "close, c3, c4, sig3, al4"}
# }
def _toy():
    rng = np.random.default_rng(0)
    close = pd.DataFrame(
        {s: 100 * np.exp(np.cumsum(rng.normal(0, 0.012, N))) for s in ("SPY", "1321.T")}, index=DAYS
    )
    c3 = pd.Series(rng.normal(0, 5, N), index=DAYS)
    c4 = pd.Series(rng.normal(0, 5, N), index=DAYS)
    sig3 = pd.DataFrame(rng.integers(-1, 2, (N, 5)), index=DAYS, columns=list("abcde")).astype(
        float
    )
    al4 = pd.Series(rng.integers(-1, 2, N), index=DAYS).astype(float)
    return close, c3, c4, sig3, al4


# {
#   "責務": {"test_input_is_past_only": "対象日以降の終値・信号・損益を書き換えても対象日の入力文が変わらないことを確認する"},
#   "引数": [],
#   "戻り値": []
# }
def test_input_is_past_only():
    close, c3, c4, sig3, al4 = _toy()
    day = DAYS[80]
    base = lj.build_input_v3(day, close, c3, c4, DAYS, sig3, al4)
    close2, c32, c42, sig32, al42 = (x.copy() for x in (close, c3, c4, sig3, al4))
    fut = DAYS >= day
    close2.loc[fut] = close2.loc[fut] * 3.0 + 50
    c32.loc[fut] = 999.0
    c42.loc[fut] = -999.0
    sig32.loc[fut] = 1.0
    al42.loc[fut] = -1.0
    assert lj.build_input_v3(day, close2, c32, c42, DAYS, sig32, al42) == base
    # 前日の信号は使うので、前日を変えると変わる(検査が効いている確認)
    sig33 = sig3.copy()
    sig33.loc[DAYS[79]] = -sig33.loc[DAYS[79]] + 1
    assert lj.build_input_v3(day, close, c3, c4, DAYS, sig33, al4) != base


# {
#   "責務": {"test_past_stats_excludes_unsettled": "決済が対象日の前に終わらない建て日を過去の成績に入れないことを確認する"},
#   "引数": [],
#   "戻り値": []
# }
def test_past_stats_excludes_unsettled():
    day = DAYS[50]
    pos = 50
    net = pd.Series(1.0, index=DAYS)
    # 決済が対象日の前に終わる最後の建て日は pos-HOLD。それより後は巨大な値にして混入を検出する
    net.loc[DAYS[pos - lj.HOLD + 1 :]] = 1e6
    rough = pd.Series(False, index=DAYS)
    rough.loc[DAYS[:10]] = True
    s = lj.past_stats(net, rough, DAYS, day)
    assert s["荒い"] == (10, 1.0)
    assert s["荒くない"][0] == pos - lj.HOLD + 1 - 10
    assert s["荒くない"][1] == 1.0
    # 建て日の最終日(建て日+HOLD-1営業日)は全て対象日より前
    last = DAYS[pos - lj.HOLD + lj.HOLD - 1]
    assert last < day


# {
#   "責務": {"test_parse_and_instruction": "回答の解析と指示文の要点を確認する"},
#   "引数": [],
#   "戻り値": []
# }
def test_parse_and_instruction():
    assert lj.parse_answer("見送り\n理由") == "見送り"
    assert lj.parse_answer("実行\n理由") == "実行"
    assert lj.parse_answer("たぶん見送り") == "parse_error"
    assert lj.parse_answer(None) == "parse_error"
    for w in (
        "0.011885",
        "0.010038",
        "材料が足りない時は「実行」",
        "費用の後で損を増やす",
        "往復10bp",
    ):
        assert w in lj.INSTRUCTION
    cmd = lj.v2.build_command(lj.INSTRUCTION, "x")
    assert "--bare" not in cmd and cmd[cmd.index("--tools") + 1] == ""
    assert lj.OUT.name == "llm_judge_pilot_v3.json"


# {
#   "責務": {"test_mechanical_skip": "機械的基準が荒い日かつ荒い日の過去平均が負の時だけ見送りになることを確認する"},
#   "引数": [],
#   "戻り値": []
# }
def test_mechanical_skip():
    def f(t, m3, m4):
        return {"today_rough": t, "stats": {"C3": {"荒い": (3, m3)}, "C4": {"荒い": (3, m4)}}}

    assert lj.mechanical_skip(f(True, -1.0, -2.0))["both"]
    assert not lj.mechanical_skip(f(True, -1.0, 2.0))["both"]
    assert lj.mechanical_skip(f(True, -1.0, 2.0))["any"]
    assert not lj.mechanical_skip(f(False, -1.0, -2.0))["both"]
    assert not lj.mechanical_skip(f(True, None, -2.0))["both"]
