"""積立ての開始日チェック(accumulate_starts_run)のテスト。

確かめること:
- 開始日は毎月1日で、事前登録の件数(52件)と一致する。窓の終わりは end で切る
- 窓の後の日の値を変えても、窓の結果は変わらない(未来を読まない)
- 窓の開始日に保存データが無い銘柄は使わず、その窓の結果は使える銘柄だけで決まる
- 一括の比べる相手は、窓の最初の日に元手を全部買い、売らない
- 合否は、勝ち割合が 0.70 以上、かつ差の中央値が 0 より大きい時だけ合格
- 固定した版は、版1の設定(config/accumulate.toml)の頻度・目標・損切りの中にある
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import tomllib
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "accumulate_starts_run", REPO / "scripts" / "research" / "accumulate_starts_run.py"
)
asr = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(asr)

_EPOCH = dt.date(1970, 1, 1)


def _day(text: str) -> int:
    return (dt.date.fromisoformat(text) - _EPOCH).days


# {
#   "責務": {"_make_series": "テスト用の1銘柄の日足（連続する日の番号、寄値と終値）を作る"},
#   "処理": [
#     "日の番号を start から n 日並べ、寄値と終値に与えた値を入れる",
#     "費用と最小数量は固定値にする"
#   ],
#   "引数": {
#     "start": "最初の日の番号", "closes": "終値の配列",
#     "opens": "寄値の配列（無しは終値と同じ）"
#   },
#   "戻り値": {"s": "銘柄の辞書（days, opens, closes, cost, unit）、accumulate_sell_run と同じ形"}
# }
def _make_series(start: int, closes, opens=None) -> dict:
    c = np.asarray(closes, dtype=float)
    o = c.copy() if opens is None else np.asarray(opens, dtype=float)
    days = np.arange(start, start + len(c), dtype=np.int64)
    return {"days": days, "opens": o, "closes": c, "cost": 0.001, "unit": 1.0}


# {
#   "責務": {"test_start_days_are_first_of_each_month":
#     "開始日が毎月1日で、事前登録の件数と先頭・末尾になることを確かめる"},
#   "処理": [
#     "2021-05-01 から 2025-08-01 までの開始日を作り、件数・先頭・末尾・1日を期待値と比べる"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_start_days_are_first_of_each_month():
    starts = asr.start_days("2021-05-01", "2025-08-01", 1)
    assert len(starts) == 52
    assert starts[0] == _day("2021-05-01")
    assert starts[-1] == _day("2025-08-01")
    assert all((_EPOCH + dt.timedelta(days=int(d))).day == 1 for d in starts)


# {
#   "責務": {"test_window_end_is_cut_at_end":
#     "窓の終わりは開始日＋窓の長さと end の小さい方になることを確かめる"},
#   "処理": [
#     "窓が end を超えない開始日と、超える開始日の両方で期待値と比べる",
#     "窓の長さが無い（末尾まで）の時は end になる"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_window_end_is_cut_at_end():
    end = _day("2026-08-29")
    assert asr.window_end(_day("2025-08-01"), 365, end) == _day("2025-08-01") + 365
    assert asr.window_end(_day("2026-06-01"), 365, end) == end
    assert asr.window_end(_day("2026-06-01"), None, end) == end


# {
#   "責務": {"test_window_result_ignores_data_after_window":
#     "窓の後の日の値を変えても、窓の結果が変わらないことを確かめる"},
#   "処理": [
#     "30日の系列を作り、窓を前半の20日とする",
#     "後半の値だけを大きく変えた系列を作り、同じ窓・同じ版の結果を比べる",
#     "月次の積立ての売る版と、一括で持つ版の両方で結果が完全に一致することを確かめる"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_window_result_ignores_data_after_window():
    start = _day("2024-01-01")
    base = np.linspace(100.0, 140.0, 30)
    changed = base.copy()
    changed[20:] = np.linspace(10.0, 500.0, 10)
    a = {"S": _make_series(start, base)}
    b = {"S": _make_series(start, changed)}
    end = start + 20
    for freq, target, stop in [("monthly", 0.10, -0.30), (None, None, None)]:
        na = asr.window_net(a, start, end, freq=freq, target=target, stop=stop, capital=1000.0)
        nb = asr.window_net(b, start, end, freq=freq, target=target, stop=stop, capital=1000.0)
        assert na == nb


# {
#   "責務": {"test_symbols_without_data_at_start_are_excluded":
#     "窓の開始日より後に始まる銘柄は使わず、その窓は使える銘柄だけで決まることを確かめる"},
#   "処理": [
#     "開始日より前から有る銘柄(EARLY)と、後から始まる銘柄(LATE)を並べる",
#     "使われた銘柄の数が1で、結果が EARLY だけの結果と一致することを確かめる"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_symbols_without_data_at_start_are_excluded():
    start = _day("2024-01-01")
    early = _make_series(start - 10, [100.0 + i for i in range(60)])
    late = _make_series(start + 5, [100.0] * 40)
    both, n = asr.window_net(
        {"EARLY": early, "LATE": late},
        start,
        start + 30,
        freq=None,
        target=None,
        stop=None,
        capital=1000.0,
    )
    only, n_only = asr.window_net(
        {"EARLY": early}, start, start + 30, freq=None, target=None, stop=None, capital=1000.0
    )
    assert n == 1
    assert n_only == 1
    assert both == only


# {
#   "責務": {"test_lump_sum_buys_at_window_start_and_holds":
#     "一括で持つ版が窓の最初の日に元手を全部入れ、売らないことを確かめる"},
#   "処理": [
#     "上がり続ける系列で一括の結果を見る。売らないので保有の時価評価の分だけ増える",
#     "同じ窓で目標10%の売る版は、途中で現金にするので結果が一括と違う"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_lump_sum_buys_at_window_start_and_holds():
    start = _day("2024-01-01")
    series = {"S": _make_series(start, np.linspace(100.0, 200.0, 50))}
    net, n = asr.window_net(
        series, start, start + 50, freq=None, target=None, stop=None, capital=1000.0
    )
    assert n == 1
    assert round(net, 6) == 897.3
    net_sell, _ = asr.window_net(
        series, start, start + 50, freq=None, target=0.10, stop=None, capital=1000.0
    )
    assert net_sell != net


# {
#   "責務": {"test_judge_requires_share_and_median":
#     "合否が、勝ち割合 0.70 以上と差の中央値の両方で決まることを確かめる"},
#   "処理": [
#     "10件の差で、勝ち7件（0.70）は合格、勝ち6件（0.60）は不合格",
#     "勝ち割合は満たすが中央値の下限を上げると不合格になることを確かめる"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_judge_requires_share_and_median():
    ok = np.array([1.0] * 7 + [-1.0] * 3)
    ng_share = np.array([1.0] * 6 + [-1.0] * 4)
    assert asr.judge_pair(ok, 0.70, 0.0)["合格"] is True
    assert asr.judge_pair(ng_share, 0.70, 0.0)["合格"] is False
    # 中央値は 1.0 なので、下限を 2.0 にすると不合格（中央値の条件が効くことの確認）
    assert asr.judge_pair(ok, 0.70, 2.0)["合格"] is False
    assert asr.judge_pair(ok, 0.70, 0.0)["勝ち割合"] == 0.7


# {
#   "責務": {"test_fixed_version_is_in_registered_grid":
#     "固定の版が版1の頻度・目標・損切りに含まれ、開始日の設定が事前登録と一致することを確かめる"},
#   "処理": [
#     "2つの設定を読み、固定の版が版1の格子に含まれるかを確かめる"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_fixed_version_is_in_registered_grid():
    acc = tomllib.loads((REPO / "config" / "accumulate.toml").read_text(encoding="utf-8"))
    starts = tomllib.loads((REPO / "config" / "accumulate_starts.toml").read_text(encoding="utf-8"))
    fixed = starts["fixed_version"]
    assert fixed["freq"] in acc["freqs"]
    assert fixed["target"] in acc["targets"]
    assert fixed["stop"] in acc["stops"]
    assert starts["starts"]["first"] == "2021-05-01"
