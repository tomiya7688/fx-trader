"""積立ての開始日チェック（日本株・ETF と為替へ広げた版）のテスト。

確かめること:
- 市場ごとの固定の版は、版2の全期間の表（results/accumulate/v2.json）の売る版の最大と一致する
- 終わりの日は config/accumulate.toml と一致する（未来を読まない設定の一致）
- 窓ごとの最小数量（unit_by_day）は、窓の中の日だけ切り出して使う（数量が大きければ買えず、損益は0）
- 窓の後の日の値を変えても、窓の結果は変わらない（未来を読まない）
- 窓ごとの統計（中央値・最悪値・プラスの割合）は、件数の数え方が正しい
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import json
import tomllib
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "accumulate_starts_markets_run",
    REPO / "scripts" / "research" / "accumulate_starts_markets_run.py",
)
asm = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(asm)

_EPOCH = dt.date(1970, 1, 1)


def _day(text: str) -> int:
    return (dt.date.fromisoformat(text) - _EPOCH).days


# {
#   "責務": {"_make_series": "テスト用の1銘柄の日足を作る"},
#   "処理": [
#     "日の番号を start から n 日並べ、寄値と終値に与えた値を入れる",
#     "最小数量は日ごとの配列（unit_by_day）として入れる。費用は固定値にする"
#   ],
#   "引数": {
#     "start": "最初の日の番号", "closes": "終値の配列", "unit": "日ごとの最小数量の配列"
#   },
#   "戻り値": {"s": "銘柄の辞書（days, opens, closes, cost, unit, unit_by_day）"}
# }
def _make_series(start: int, closes, unit) -> dict:
    c = np.asarray(closes, dtype=float)
    days = np.arange(start, start + len(c), dtype=np.int64)
    u = np.broadcast_to(np.asarray(unit, dtype=float), c.shape).copy()
    return {
        "days": days,
        "opens": c.copy(),
        "closes": c,
        "cost": 0.001,
        "unit": float(u[0]),
        "unit_by_day": u,
    }


# {
#   "責務": {"test_fixed_versions_match_v2_table": "固定の版が版2の表の最大と一致するか確かめる"},
#   "処理": [
#     "v2.json の市場の表から売る版の最大を取る",
#     "設定の固定の版と比べる（損切り0.0は無し）"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_fixed_versions_match_v2_table() -> None:
    sc = tomllib.loads(
        (REPO / "config" / "accumulate_starts_markets.toml").read_text(encoding="utf-8")
    )
    v2 = json.loads((REPO / "results" / "accumulate" / "v2.json").read_text(encoding="utf-8"))
    for mk in sc["markets"]["names"]:
        table = v2["markets"][mk]["版"]
        sells = {k: r for k, r in table.items() if r["spec"]["target"] is not None}
        best = max(sells.values(), key=lambda r: r["費用の後の円"])["spec"]
        fx = sc["fixed_version"][mk]
        assert fx["freq"] == best["freq"], mk
        assert fx["target"] == best["target"], mk
        assert (fx["stop"] or None) == (best["stop"] or None), mk


# {
#   "責務": {"test_end_matches_accumulate": "終わりの日が accumulate.toml と一致するか確かめる"},
#   "処理": ["両方の TOML の end を比べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_end_matches_accumulate() -> None:
    sc = tomllib.loads(
        (REPO / "config" / "accumulate_starts_markets.toml").read_text(encoding="utf-8")
    )
    acc = tomllib.loads((REPO / "config" / "accumulate.toml").read_text(encoding="utf-8"))
    assert sc["end"] == acc["end"]


# {
#   "責務": {"test_window_uses_unit_by_day": "窓の日ごとの最小数量を使うことを確かめる"},
#   "処理": [
#     "最小数量1は損益が正、非常に大きいと損益0"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_window_uses_unit_by_day() -> None:
    start = _day("2022-01-03")
    closes = np.linspace(100.0, 200.0, 60)
    series = {"A": _make_series(start, closes, unit=1.0)}
    small, _ = asm.window_net(
        series, start, start + 60, freq=None, target=None, stop=None, capital=1000.0
    )
    series_big = {"A": _make_series(start, closes, unit=1e9)}
    big, _ = asm.window_net(
        series_big, start, start + 60, freq=None, target=None, stop=None, capital=1000.0
    )
    assert small > 0.0
    assert big == 0.0


# {
#   "責務": {"test_window_ignores_future": "窓の後の値を変えても結果が変わらないか"},
#   "処理": [
#     "窓の後の終値と最小数量を変えて比べる",
#     "差が出なければ未来を読んでいない"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_window_ignores_future_with_unit_by_day() -> None:
    start = _day("2022-01-03")
    n = 90
    closes = np.linspace(100.0, 150.0, n)
    unit = np.ones(n)
    s1 = {"A": _make_series(start, closes, unit)}
    closes2 = closes.copy()
    closes2[60:] = 9999.0
    unit2 = unit.copy()
    unit2[60:] = 50.0
    s2 = {"A": _make_series(start, closes2, unit2)}
    kw = dict(freq="weekly", target=0.10, stop=-0.30, capital=1000.0)
    a, _ = asm.window_net(s1, start, start + 60, **kw)
    b, _ = asm.window_net(s2, start, start + 60, **kw)
    assert a == b


# {
#   "責務": {"test_window_stats_counts": "窓ごとの統計が正しく数えられるか確かめる"},
#   "処理": ["既知の値 [1,-2,3,0] で中央値・最悪値・割合を比べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_window_stats_counts() -> None:
    st = asm.window_stats(np.array([1.0, -2.0, 3.0, 0.0]))
    assert st["中央値"] == 0.5
    assert st["最悪値"] == -2.0
    assert st["プラスの窓の割合"] == 0.5
    assert st["件数"] == 4


# {
#   "責務": {"test_start_days_count": "開始日が毎月1日で、事前登録の52件になることを確かめる"},
#   "処理": ["2021-05-01 から 2025-08-01 までの開始日を作り、件数と末尾を比べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_start_days_count() -> None:
    days = asm.start_days("2021-05-01", "2025-08-01", 1)
    assert len(days) == 52
    assert str(_EPOCH + dt.timedelta(days=int(days[-1]))) == "2025-08-01"


# {
#   "責務": {"test_first_start_after_data_start": "最初の開始日が銘柄の開始日より後か"},
#   "処理": [
#     "v2.json の日本株の銘柄の始めの日付の最大を取る",
#     "設定の最初の開始日（jp）が、その日より後の月初めであることを比べる"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_first_start_after_data_start() -> None:
    sc = tomllib.loads(
        (REPO / "config" / "accumulate_starts_markets.toml").read_text(encoding="utf-8")
    )
    v2 = json.loads((REPO / "results" / "accumulate" / "v2.json").read_text(encoding="utf-8"))
    latest = max(v["始め"] for v in v2["markets"]["jp"]["銘柄"].values())
    first = sc["starts"]["first_by_market"]["jp"]
    assert first > latest
    assert first.endswith("-01")
    assert dt.date.fromisoformat(first) - dt.date.fromisoformat(latest) < dt.timedelta(days=31)
