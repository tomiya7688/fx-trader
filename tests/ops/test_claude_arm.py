"""Claudeの予想の記録を、先読みなしで作り、費用の後の値で正しく評価することを確かめます。

建てる日より後の価格を使う記録、建てる日の後に作られた記録は拒否されることを確かめます。
"""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "claude_arm", ROOT / "scripts" / "ops" / "claude_arm.py"
)
claude_arm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(claude_arm)


def _rec(**over):
    base = {
        "made_at": "2026-12-07T15:00:00Z",
        "symbol": "SPY",
        "day": "2026-12-08",
        "direction": "up",
        "data_through": "2026-12-04",
        "basis": "テスト",
    }
    base.update(over)
    return base


# {
#   "責務": {"test_valid_record_passes": "先読みのない記録は通る"},
#   "引数": {},
#   "戻り値": []
# }
def test_valid_record_passes():
    assert claude_arm.validate_record(_rec())["direction"] == "up"


# {
#   "責務": {"test_record_made_after_the_day_is_rejected": "建てる日の後に作られた記録は拒否する"},
#   "引数": {},
#   "戻り値": []
# }
def test_record_made_after_the_day_is_rejected():
    with pytest.raises(ValueError):
        claude_arm.validate_record(_rec(made_at="2026-12-08T15:00:00Z"))


# {
#   "責務": {"test_price_from_the_day_is_rejected": "使った価格が建てる日以降なら拒否する"},
#   "引数": {},
#   "戻り値": []
# }
def test_price_from_the_day_is_rejected():
    with pytest.raises(ValueError):
        claude_arm.validate_record(_rec(data_through="2026-12-08"))


# {
#   "責務": {"test_score_sign_follows_direction": "向きどおりの符号で、費用を引く"},
#   "引数": {},
#   "戻り値": []
# }
def test_score_sign_follows_direction():
    bar = {"open": 100.0, "close": 101.0}  # +100bp
    up = claude_arm.score(_rec(direction="up"), bar, cost_bp=10.0)
    down = claude_arm.score(_rec(direction="down"), bar, cost_bp=10.0)
    assert up == pytest.approx(90.0)
    assert down == pytest.approx(-110.0)


# {
#   "責務": {"test_judgment_waits_until_enough_trades": "120件に届くまで判定を出さない"},
#   "引数": {},
#   "戻り値": []
# }
def test_judgment_waits_until_enough_trades():
    s = claude_arm.summarize([50.0] * 119)
    assert s["judgment"] == "判定待ち"
    # 平均が正で t が2以上(値は 40 と 60 を交互に並べる)なら合格
    alt = [40.0, 60.0] * 60
    assert claude_arm.summarize(alt)["judgment"] == "合格"
    # 平均が負なら不合格
    assert claude_arm.summarize([-40.0, -60.0] * 60)["judgment"] == "不合格"
