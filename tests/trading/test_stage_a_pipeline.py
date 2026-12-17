"""段階Aの層1→層2→層3を、手計算の小さな例で通しで確かめる。実データは使わない。"""
# ruff: noqa: E501

import pytest

from fx_trader.trading.stage_a_aggregate import (
    Decision,
    MethodSpec,
    Opinion,
    aggregate,
    decision_to_opinion,
    fit_clusters,
    fit_ivw_weights,
    select_topk,
)
from fx_trader.trading.stage_a_split import (
    CONFIRM_START,
    HOLDOUT_DATE,
    PERIOD_START,
    confirm_end_ms,
    discovery_end_ms,
)

T = 100

# 結果の種類(値の持ち方, 足) -> 3つの予想器の層1の出力 x(bp、向き付き)。1hは2つの持ち方が足を共有する
KINDS = {
    ("bin2", "1h"): [4, 2, -1],
    ("logret", "1h"): [3, -3, 6],
    ("bin2", "4h"): [-2, -4, -6],
}


# {
#   "責務": {"run_pipeline": "層1の出力から層2(種類ごと)、層3(足ごと)へ通し、足ごとの最終の判断を返す"},
#   "処理": ["種類ごとに3つの予想器を層2で束ねる", "層2の判断を Opinion に直す", "同じ足の種類を層3で束ねる"],
#   "引数": {"spec2": "層2の方法", "fit2": "層2のfit", "spec3": "層3の方法", "fit3": "層3のfit"},
#   "戻り値": {"out": "足 -> Decision"}
# }
def run_pipeline(spec2, fit2, spec3, fit3):
    by_frame: dict[str, list[Opinion]] = {}
    for (rep, frame), xs in KINDS.items():
        ops = [Opinion(pid=p, x=x, conf=0.5, t_avail=T) for p, x in zip("abc", xs, strict=True)]
        d2 = aggregate(ops, spec2, T, fit2)
        by_frame.setdefault(frame, []).append(decision_to_opinion(f"{rep}|{frame}", d2, T))
    return {f: aggregate(o, spec3, T, fit3) for f, o in by_frame.items()}


def _eq(d: Decision, side: int, ev: float, enter: bool):
    assert (d.side, d.enter) == (side, enter)
    assert d.ev == pytest.approx(ev)


# 手計算: 層2の判断(向き付き) 1h = [5/3, 2]、4h = [-4]
def test_pipeline_vote_and_mean():
    for name in ("vote", "mean"):
        out = run_pipeline(MethodSpec(name), {}, MethodSpec(name), {})
        _eq(out["1h"], +1, 11 / 6, True)
        _eq(out["4h"], -1, 4.0, True)


# 手計算: k0=1。層2は 5/4、3/2、-3。層3の1hは平均 11/8 を 2/3 倍 = 11/12、4hは -3 の 1/2 倍 = -3/2
def test_pipeline_shrink():
    spec = MethodSpec("shrink", {"k0": 1})
    out = run_pipeline(spec, {}, spec, {})
    _eq(out["1h"], +1, 11 / 12, True)
    _eq(out["4h"], -1, 1.5, True)


# 手計算: 層2の重み a=1,b=2,c=1 で 7/4、3/4、-4。層3の重み 1h内は 1:3 で (7/4+9/4)/4 = 1、4hは -4
def test_pipeline_ivw():
    spec = MethodSpec("ivw")
    fit3 = {"weights": {"bin2|1h": 1.0, "logret|1h": 3.0, "bin2|4h": 1.0}}
    out = run_pipeline(spec, {"weights": {"a": 1.0, "b": 2.0, "c": 1.0}}, spec, fit3)
    _eq(out["1h"], +1, 1.0, True)
    _eq(out["4h"], -1, 4.0, True)


# 手計算: 閾値0.75。層2は 1hの2種類が一致割合2/3で見送り(0)、4hは全員一致で -4。層3の1hは全員0で見送り
def test_pipeline_agreement():
    spec = MethodSpec("agreement", {"thr": 0.75})
    out = run_pipeline(spec, {}, spec, {})
    assert out["1h"].enter is False and out["1h"].side == 0
    _eq(out["4h"], -1, 4.0, True)


# 層2が1hで 5/4,3/2 を出すshrinkのとき、層3が agreement 0.6 なら全員正で平均 11/8
def test_pipeline_mixed_families():
    out = run_pipeline(
        MethodSpec("shrink", {"k0": 1}), {}, MethodSpec("agreement", {"thr": 0.6}), {}
    )
    _eq(out["1h"], +1, 11 / 8, True)
    _eq(out["4h"], -1, 3.0, True)


# 境界は発見期間の終わり(確認期間の始め)の直前の1msまで。それ以降の行は学習に使えない
def test_fit_rejects_rows_after_discovery_end():
    end = discovery_end_ms("fx") - 1
    ok = ([end - 10, end], [1.0, 2.0])
    bad = ([end - 10, end + 1], [1.0, 2.0])
    assert fit_ivw_weights({"a": ok}, end)["a"] > 0
    assert select_topk({"a": ok}, 1, end) == ["a"]
    for fn in (
        lambda: fit_ivw_weights({"a": bad}, end),
        lambda: select_topk({"a": bad}, 1, end),
        lambda: fit_clusters({"a": bad, "b": bad}, 0.5, end),
    ):
        with pytest.raises(ValueError):
            fn()


def test_split_dates_are_midpoints_and_before_holdout():
    import datetime as dt

    end = dt.date(*HOLDOUT_DATE)
    assert end == dt.date(2026, 8, 29)
    for asset, start in PERIOD_START.items():
        s, c = dt.date(*start), dt.date(*CONFIRM_START[asset])
        assert (c - s).days == (end - c).days  # 暦日の中点
    assert CONFIRM_START == {"fx": (2019, 5, 1), "crypto": (2023, 12, 22)}
    assert discovery_end_ms("fx") < confirm_end_ms()
