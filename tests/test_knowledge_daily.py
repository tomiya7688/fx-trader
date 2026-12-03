"""開始時の要約が、定期の確認の状態と引き継ぎを表示することを確かめます。"""

import datetime as dt
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _knowledge():
    spec = importlib.util.spec_from_file_location("knowledge", ROOT / "scripts" / "knowledge.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# {
#   "責務": {"test_daily_status_lines": "状態がなければ何も出さず、引き継ぎと古さを表示する"},
#   "引数": {"tmp_path": "一時の置き場"},
#   "戻り値": []
# }
def test_daily_status_lines(tmp_path):
    k = _knowledge()
    now = dt.datetime(2026, 12, 6, 0, 0, tzinfo=dt.UTC)
    assert k.daily_status(tmp_path, now) == []
    path = tmp_path / "results" / "ops" / "daily_status.json"
    path.parent.mkdir(parents=True)
    body = {"ran_at": "2026-12-05T23:00:00+00:00", "alerts": []}
    path.write_text(json.dumps(body), encoding="utf-8")
    text = "\n".join(k.daily_status(tmp_path, now))
    assert "問題なし" in text and "止まって" not in text
    body = {"ran_at": "2026-12-03T00:00:00+00:00", "alerts": ["失敗: 3規則の前向き"]}
    path.write_text(json.dumps(body), encoding="utf-8")
    text = "\n".join(k.daily_status(tmp_path, now))
    assert "失敗: 3規則の前向き" in text and "止まって" in text
