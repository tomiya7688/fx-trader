import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "research"))
import r33_spread_in_fills as r33  # noqa: E402


def test_match_uses_strictly_earlier_quote():
    tops = np.array([1000, 2000, 3000])
    got = r33.match_quotes(np.array([999, 1000, 1001, 2000, 3500, 9000]), tops, 2000)
    # 同じ時刻の気配は使わない。古すぎる気配は使わない
    assert got.tolist() == [-1, -1, 0, 0, 2, -1]


def test_later_quotes_do_not_change_match():
    trades = np.array([1500, 2500])
    base = r33.match_quotes(trades, np.array([1000, 2000]), 2000)
    more = r33.match_quotes(trades, np.array([1000, 2000, 2600, 2700]), 2000)
    assert base.tolist() == more.tolist()


def test_effective_and_quoted_half_spread():
    buy = np.array([True, False, False])
    price = np.array([101.0, 99.0, 100.0])
    bid = np.array([99.0, 99.0, 99.0])
    ask = np.array([101.0, 101.0, 101.0])
    eff, half = r33.half_spreads(buy, price, bid, ask)
    assert eff.tolist() == pytest.approx([100.0, 100.0, 0.0])
    assert half.tolist() == pytest.approx([100.0, 100.0, 100.0])


def test_summarize_and_verdict():
    eff = np.array([10.0] * 95 + [-1.0] * 5)
    half = np.full(100, 9.0)
    s = r33.summarize(eff, half, 100, 0.8, 0.9)
    assert s["judged"] and s["embedded"]
    assert s["ratio"] == pytest.approx((950 - 5) / 900)
    assert s["adverse_share"] == pytest.approx(0.95)
    assert not r33.summarize(eff * 0.5, half, 100, 0.8, 0.9)["embedded"]
    assert not r33.summarize(eff[:99], half[:99], 100, 0.8, 0.9)["judged"]
    assert (
        r33.verdict({"a": s, "b": r33.summarize(eff[:1], half[:1], 100, 0.8, 0.9)}) == "入っている"
    )
    bad = r33.summarize(eff * 0.5, half, 100, 0.8, 0.9)
    assert r33.verdict({"a": s, "b": bad}) == "確かめられない"
    assert r33.verdict({}) == "確かめられない"


def test_clock_offsets_pairs_same_price_and_size():
    public = [(1000, 5.0, 1.0), (9000, 5.0, 2.0), (20000, 7.0, 1.0)]
    live = [(1003, 5.0, 1.0), (1003, 5.0, 1.0), (9001, 5.0, 2.0), (40000, 7.0, 1.0)]
    assert sorted(r33.clock_offsets(public, live, 5000)) == [1, 3]


# {
#   "責務": {"test_overall_needs_complete_data": "日の欠けか時計のずれで判定が無効になる"},
#   "処理": ["そろった時、日が欠けた時、時計が合わない時を比べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_overall_needs_complete_data() -> None:
    passed = {"A": {"judged": True, "embedded": True}}
    assert r33.overall(passed, True, []) == "入っている"
    assert r33.overall(passed, True, ["2026-12-08"]) == "無効"
    assert r33.overall(passed, False, []) == "無効"
