"""毎日の前向きの確認が、比率の取り込みの範囲と銘柄を正しく作ることを確かめます。"""

import datetime as dt
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _daily():
    spec = importlib.util.spec_from_file_location(
        "daily_forward", ROOT / "scripts" / "ops" / "daily_forward.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# {
#   "責務": {"test_metrics_step_covers_recent_days": "保存済みの銘柄を、昨日までの直近の日について取り込む"},
#   "引数": {"tmp_path": "一時の置き場"},
#   "戻り値": []
# }
def test_metrics_step_covers_recent_days(tmp_path):
    folder = tmp_path / "metrics"
    (folder / "ETHUSDT").mkdir(parents=True)
    (folder / "BTCUSDT").mkdir()
    _, cmd, _ = _daily().metrics_step(folder, dt.date(2026, 12, 4))
    assert cmd[cmd.index("--start") + 1] == "2026-11-27"
    assert cmd[cmd.index("--end") + 1] == "2026-12-03"
    assert cmd[cmd.index("--symbols") + 1 :] == ["BTCUSDT", "ETHUSDT"]
    assert cmd[cmd.index("--out") + 1] == tmp_path.as_posix()


# {
#   "責務": {"test_metrics_step_without_folder": "置き場がなければ、手順を作らない"},
#   "引数": {"tmp_path": "一時の置き場"},
#   "戻り値": []
# }
def test_metrics_step_without_folder(tmp_path):
    assert _daily().metrics_step(tmp_path / "none", dt.date(2026, 12, 4)) is None
