import importlib.util
from pathlib import Path

_p = Path(__file__).resolve().parents[2] / "scripts" / "research" / "llm_judge_pilot_v2.py"
_s = importlib.util.spec_from_file_location("llm_judge_pilot_v2", _p)
lj = importlib.util.module_from_spec(_s)
_s.loader.exec_module(lj)


# {
#   "責務": {"test_v2_instruction_and_command": "v2の指示文に閾値と2語が入り、コマンドが--tools空・--bareなしであることを確認する"},
#   "引数": [],
#   "戻り値": []
# }
def test_v2_instruction_and_command():
    for w in ("0.011885", "0.010038", "上位1/3", "見送り", "実行"):
        assert w in lj.INSTRUCTION
    cmd = lj.build_command(lj.INSTRUCTION, "x")
    assert cmd[cmd.index("--tools") + 1] == ""
    assert "--bare" not in cmd
    assert lj.OUT.name == "llm_judge_pilot_v2.json"
