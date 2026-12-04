"""費用の正本(fx_trader.costs)が、手数料の表・保守側の既定・単調さを守ることを確かめます。"""

import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fx_trader.costs import (
    CostModel,
    canonical_net_bp,
    load_cost_model,
    load_fx_cost_model,
    roundtrip_cost_bp,
)

ROOT = Path(__file__).resolve().parents[2]
HOUR = 3_600_000


# {
#   "責務": {"_model": "試験用の小さい費用の表を作る"},
#   "引数": {},
#   "戻り値": ["費用の模型"]
# }
def _model() -> CostModel:
    median = {"AAA": np.arange(24, dtype=float), "BBB": np.full(24, 2.0)}
    p75 = {k: v + 1.0 for k, v in median.items()}
    median["AAA"] = median["AAA"].copy()
    median["AAA"][5] = np.nan
    return CostModel(
        fee_oneway_bp={"AAA": 0.0, "BBB": 3.0},
        spread_bp={"median": median, "p75": p75},
        slip_notional=np.array([1e4, 1e5, 1e6]),
        slip_curves={"AAA": np.array([0.0, 1.0, 5.0]), "BBB": np.array([2.0, 4.0, 9.0])},
        slip_fallback="BBB",
        carry_rate=0.0004,
        carry_hour_jst=6,
    )


# 日本時間 hour 時の時刻(ms)。基準日の0時(日本時間)は UTC の前日15時
def _jst(hour: int) -> int:
    return 20_000 * 24 * HOUR - 9 * HOUR + hour * HOUR


# {
#   "責務": {"test_fee_matches_symbol_table": "手数料の往復が、設定の片道の2倍になる"},
#   "引数": {},
#   "戻り値": []
# }
def test_fee_matches_symbol_table():
    table = tomllib.loads((ROOT / "config" / "gmo_symbols.toml").read_text(encoding="utf-8"))
    model = load_cost_model(ROOT / "config")
    for symbol, one_way in table["fee_oneway_bp"].items():
        cost = roundtrip_cost_bp(symbol, "gmo_leverage", _jst(12), 30_000.0, model=model)
        assert cost.fee_bp == pytest.approx(2 * one_way)
        assert not cost.fee_assumed


# {
#   "責務": {"test_spread_uses_jst_hour":
#     "スプレッドは日本時間の時の値を引き、同じ時なら日付に依らない"},
#   "引数": {},
#   "戻り値": []
# }
def test_spread_uses_jst_hour():
    model = _model()
    a = roundtrip_cost_bp("AAA", "gmo_leverage", _jst(7), 1e4, model=model)
    b = roundtrip_cost_bp("AAA", "gmo_leverage", _jst(7) - 400 * 24 * HOUR, 1e4, model=model)
    assert a.spread_bp == b.spread_bp == pytest.approx(7.0)
    high = roundtrip_cost_bp("AAA", "gmo_leverage", _jst(7), 1e4, quantile="p75", model=model)
    assert high.spread_bp == pytest.approx(8.0)
    assert not a.spread_assumed


# {
#   "責務": {"test_unknown_symbol_is_conservative":
#     "未知の銘柄は、測った中の最大の手数料と価格差を置き、仮定と印を付ける"},
#   "引数": {},
#   "戻り値": []
# }
def test_unknown_symbol_is_conservative():
    cost = roundtrip_cost_bp("ZZZ", "gmo_leverage", _jst(3), 1e4, model=_model())
    assert cost.fee_bp == pytest.approx(6.0)
    assert cost.spread_bp == pytest.approx(23.0)
    assert cost.slip_bp == pytest.approx(2.0)
    assert cost.fee_assumed and cost.spread_assumed and cost.slip_assumed


# {
#   "責務": {"test_missing_hour_uses_symbol_maximum":
#     "記録のない時は、その銘柄の最大を置き、仮定と印を付ける"},
#   "引数": {},
#   "戻り値": []
# }
def test_missing_hour_uses_symbol_maximum():
    cost = roundtrip_cost_bp("AAA", "gmo_leverage", _jst(5), 1e4, model=_model())
    assert cost.spread_bp == pytest.approx(23.0)
    assert cost.spread_assumed


# {
#   "責務": {"test_cost_never_falls_with_notional":
#     "建玉が大きくなっても費用は下がらず、曲線の外は仮定と印を付ける"},
#   "引数": {},
#   "戻り値": []
# }
def test_cost_never_falls_with_notional():
    model = load_cost_model(ROOT / "config")
    sizes = [1.0, 1e3, 1e4, 2e4, 3e4, 1e5, 3e5, 1e6, 3e6, 1e7, 3e7]
    for symbol in ("BTC", "ADA", "ATOM"):
        totals = [
            roundtrip_cost_bp(symbol, "gmo_leverage", _jst(12), n, model=model).total_bp
            for n in sizes
        ]
        assert totals == sorted(totals)
    assert roundtrip_cost_bp("BTC", "gmo_leverage", _jst(12), 3e7, model=model).slip_assumed
    assert not roundtrip_cost_bp("BTC", "gmo_leverage", _jst(12), 3e4, model=model).slip_assumed


# {
#   "責務": {"test_carry_counts_crossings": "持ち越しは日本時間6時をまたいだ回数だけ掛かる"},
#   "引数": {},
#   "戻り値": []
# }
def test_carry_counts_crossings():
    model = _model()
    inside = roundtrip_cost_bp("AAA", "gmo_leverage", _jst(7), 1e4, hold_ms=HOUR, model=model)
    across = roundtrip_cost_bp("AAA", "gmo_leverage", _jst(5), 1e4, hold_ms=2 * HOUR, model=model)
    assert inside.carry_bp == 0.0
    assert across.carry_bp == pytest.approx(4.0)


# {
#   "責務": {"test_table_matches_scalar_and_ignores_later_rows":
#     "表の計算は1件ずつの計算と同じで、後の行を変えても前の行は変わらない"},
#   "引数": {},
#   "戻り値": []
# }
def test_table_matches_scalar_and_ignores_later_rows():
    model = _model()
    symbols = ["AAA", "BBB", "ZZZ"]
    ts = np.array([_jst(5), _jst(10), _jst(23)])
    hold = np.array([2 * HOUR, HOUR, 8 * HOUR])
    notional = np.array([1e4, 5e4, 2e6])
    full = model.table(symbols, ts, hold, notional)
    for i in range(3):
        one = roundtrip_cost_bp(
            symbols[i], "gmo_leverage", int(ts[i]), float(notional[i]), int(hold[i]), model=model
        )
        assert full["total_bp"].iloc[i] == pytest.approx(one.total_bp)
    changed = model.table(["AAA", "BBB", "BBB"], np.r_[ts[:2], _jst(1)], hold, notional)
    pd.testing.assert_frame_equal(full.iloc[:2], changed.iloc[:2])


# {
#   "責務": {"test_invalid_input_is_rejected": "未知の取引所、正でない建玉、未知の分位は止める"},
#   "引数": {},
#   "戻り値": []
# }
def test_invalid_input_is_rejected():
    model = _model()
    with pytest.raises(ValueError, match="取引所"):
        roundtrip_cost_bp("AAA", "bitbank", _jst(1), 1e4, model=model)
    with pytest.raises(ValueError, match="建玉"):
        roundtrip_cost_bp("AAA", "gmo_leverage", _jst(1), 0.0, model=model)
    with pytest.raises(ValueError, match="分位"):
        roundtrip_cost_bp("AAA", "gmo_leverage", _jst(1), 1e4, quantile="p10", model=model)


# {
#   "責務": {"test_falling_slip_curve_is_rejected":
#     "建玉が大きいほど滑りが小さい曲線は読み込みで止める"},
#   "引数": {},
#   "戻り値": []
# }
def test_falling_slip_curve_is_rejected():
    base = _model()
    with pytest.raises(ValueError, match="滑りの曲線"):
        CostModel(
            fee_oneway_bp=base.fee_oneway_bp,
            spread_bp=base.spread_bp,
            slip_notional=base.slip_notional,
            slip_curves={"BBB": np.array([2.0, 1.0, 9.0])},
            slip_fallback="BBB",
            carry_rate=0.0,
            carry_hour_jst=6,
        )


# {
#   "責務": {"test_canonical_net_replaces_table_cost":
#     "表の仮定の費用を足し戻して、正本の費用を引く"},
#   "引数": {},
#   "戻り値": []
# }
def test_canonical_net_replaces_table_cost():
    out = canonical_net_bp(np.array([10.0, -1.0]), 2.0, np.array([5.0, 3.0]))
    np.testing.assert_allclose(out, [7.0, -2.0])


# {
#   "責務": {"test_spread_already_in_price":
#     "約定価格に価格差が入っている値には、価格差の項だけを0にして、ほかは変えない"},
#   "引数": {},
#   "戻り値": []
# }
def test_spread_already_in_price():
    model = _model()
    args = ("ZZZ", "gmo_leverage", _jst(5), 1e4)
    full = roundtrip_cost_bp(*args, hold_ms=2 * HOUR, delay_bp=1.0, model=model)
    inside = roundtrip_cost_bp(
        *args, hold_ms=2 * HOUR, delay_bp=1.0, spread_in_price=True, model=model
    )
    assert inside.spread_bp == 0.0 and not inside.spread_assumed
    assert inside.total_bp == pytest.approx(full.total_bp - full.spread_bp)
    assert (inside.fee_bp, inside.slip_bp, inside.carry_bp) == (
        full.fee_bp,
        full.slip_bp,
        full.carry_bp,
    )


# {
#   "責務": {"_rebuild": "試験用の表の一部を差し替えて作り直す"},
#   "引数": {"changes": "差し替える欄"},
#   "戻り値": ["費用の模型"]
# }
def _rebuild(**changes) -> CostModel:
    base = _model()
    fields = {name: getattr(base, name) for name in base.__dataclass_fields__}
    return CostModel(**{**fields, **changes})


# {
#   "責務": {"test_broken_slip_table_is_rejected":
#     "欠けた値、負の値、1点だけ、空の滑りの表は読み込みで止める"},
#   "引数": {"notional": "建玉の列", "curve": "滑りの列"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("notional", "curve"),
    [
        ([1e4, 1e5], [1.0, np.nan]),
        ([1e4, np.nan], [1.0, 2.0]),
        ([1e4, 1e5], [-1.0, 2.0]),
        ([1e4], [1.0]),
        ([], []),
    ],
)
def test_broken_slip_table_is_rejected(notional, curve):
    with pytest.raises(ValueError, match="滑りの曲線"):
        _rebuild(slip_notional=np.array(notional), slip_curves={"BBB": np.array(curve)})


# {
#   "責務": {"test_broken_spread_table_is_rejected":
#     "24個でない、全部欠け、負や無限の価格差の表は読み込みで止める"},
#   "引数": {"row": "1銘柄の価格差の列"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    "row",
    [
        np.ones(23),
        np.full(24, np.nan),
        np.r_[-1.0, np.ones(23)],
        np.r_[np.inf, np.ones(23)],
        np.r_[np.nan, -1.0, np.ones(22)],
        np.r_[np.nan, np.inf, np.ones(22)],
    ],
)
def test_broken_spread_table_is_rejected(row):
    with pytest.raises(ValueError, match="価格差の表"):
        _rebuild(spread_bp={"median": {"BBB": row}, "p75": {"BBB": np.ones(24)}})


# {
#   "責務": {"test_invalid_delay_is_rejected": "負や有限でない遅れの費用は止める"},
#   "引数": {"delay": "遅れの値"},
#   "戻り値": []
# }
@pytest.mark.parametrize("delay", [-1.0, np.nan, np.inf])
def test_invalid_delay_is_rejected(delay):
    with pytest.raises(ValueError, match="遅れ"):
        roundtrip_cost_bp("AAA", "gmo_leverage", _jst(1), 1e4, delay_bp=delay, model=_model())


# {
#   "責務": {"test_empty_table": "取引が0件の時は、空の表を返す"},
#   "引数": {},
#   "戻り値": []
# }
def test_empty_table():
    assert len(_model().table([], [], [], [])) == 0


# {
#   "責務": {"test_fx_venue_uses_fx_fees_and_no_holding_cost":
#     "FXの区分は、FXの手数料表を使い、持ち越しを足さず、渡した滑りに仮定の印を付ける"},
#   "引数": {},
#   "戻り値": []
# }
def test_fx_venue_uses_fx_fees_and_no_holding_cost():
    table = tomllib.loads((ROOT / "config" / "gmo_symbols.toml").read_text(encoding="utf-8"))
    model = load_fx_cost_model(ROOT / "config", slip_roundtrip_bp=2.0)
    cost = roundtrip_cost_bp(
        "MXN_JPY", "gmo_fx", _jst(1), 100_000.0, hold_ms=30 * 24 * HOUR, model=model
    )
    assert cost.fee_bp == pytest.approx(2 * table["fx_fee_oneway_bp"]["MXN_JPY"])
    assert not cost.fee_assumed
    assert cost.spread_bp > 0 and not cost.spread_assumed
    assert cost.slip_bp == pytest.approx(2.0) and cost.slip_assumed
    assert cost.carry_bp == 0.0 and not cost.carry_assumed
    assert cost.total_bp == pytest.approx(cost.fee_bp + cost.spread_bp + 2.0)


# {
#   "責務": {"test_fx_venue_in_price_and_p75": "約定価格の版は価格差を足さず、75%点の版は中央値以上になる"},
#   "引数": {},
#   "戻り値": []
# }
def test_fx_venue_in_price_and_p75():
    model = load_fx_cost_model(ROOT / "config")
    mid = roundtrip_cost_bp("MXN_JPY", "gmo_fx", _jst(1), 1e5, model=model)
    high = roundtrip_cost_bp("MXN_JPY", "gmo_fx", _jst(1), 1e5, quantile="p75", model=model)
    inside = roundtrip_cost_bp(
        "MXN_JPY", "gmo_fx", _jst(1), 1e5, model=model, spread_in_price=True
    )
    assert high.spread_bp >= mid.spread_bp
    assert inside.spread_bp == 0.0 and inside.total_bp == pytest.approx(inside.fee_bp)


# {
#   "責務": {"test_venues_do_not_mix": "FXの模型へ暗号資産の区分を渡すと止める。逆も同じ"},
#   "引数": {},
#   "戻り値": []
# }
def test_venues_do_not_mix():
    fx = load_fx_cost_model(ROOT / "config")
    with pytest.raises(ValueError):
        roundtrip_cost_bp("MXN_JPY", "gmo_leverage", _jst(1), 1e5, model=fx)
    with pytest.raises(ValueError):
        roundtrip_cost_bp("BTC", "gmo_fx", _jst(1), 1e5, model=load_cost_model(ROOT / "config"))
    with pytest.raises(ValueError):
        load_fx_cost_model(ROOT / "config", slip_roundtrip_bp=-1.0)
