"""先行遅行の再採点(R26)の部品が、口座の取り方・費用の引き方・円・合否を守ることを確かめます。"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from fx_trader.costs import CostModel

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "xlag_canonical_rescore", ROOT / "scripts" / "research" / "xlag_canonical_rescore.py"
)
xc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(xc)

DAY = 86_400
CFG = {"test_start": "2026-02-01", "test_end": "2026-02-11", "slip_bp": 1.0}
START = xc.exit_split.r18.epoch(CFG["test_start"])
RULE = {"vol_quantile": 1.0, "move_quantile": 0.0}


# {
#   "責務": {"_table": "検証前の1件と、検証中の3件を持つ小さい取引の表を作る"},
#   "引数": {"pnl": "費用前の損益の列"},
#   "戻り値": ["列の辞書"]
# }
def _table(pnl):
    signal = np.array([START - DAY, START + 100, START + 130, START + DAY])
    return {
        "signal_s": signal,
        "entry_s": signal + 1,
        "close_s": signal + 61,
        "hold": np.full(4, 60),
        "way": np.ones(4),
        "pnl_bp": np.asarray(pnl, dtype=float),
        "vol1h": np.ones(4),
        "lead_move60": np.full(4, 30.0),
    }


# {
#   "責務": {"_model": "全部の値が分かる費用の表を作る"},
#   "引数": {},
#   "戻り値": ["費用の模型"]
# }
def _model():
    spread = {q: {"AAA": np.full(24, 4.0)} for q in ("median", "p75")}
    return CostModel(
        fee_oneway_bp={"AAA": 3.0},
        spread_bp=spread,
        slip_notional=np.array([1e4, 1e6]),
        slip_curves={"AAA": np.array([2.0, 2.0])},
        slip_fallback="AAA",
        carry_rate=0.0,
        carry_hour_jst=6,
    )


# {
#   "責務": {"test_taken_matches_r18_account": "口座の取り方は、R18の固定のしきい値の口座と同じ"},
#   "引数": {},
#   "戻り値": []
# }
def test_taken_matches_r18_account():
    tables = {"AAA": _table([5.0, 10.0, 20.0, -4.0])}
    taken = xc.take(tables, RULE, 60, CFG)
    ref = xc.exit_split.account_fixed(tables, tables, {"AAA": 3.0}, RULE, 60, CFG)
    # 2件目は1件目の返しの前なので取らない
    assert taken["pnl_bp"].tolist() == [10.0, -4.0]
    assert list(taken["symbol"]) == ["AAA", "AAA"]
    np.testing.assert_allclose(taken["pnl_bp"] - 7.0, ref["net"])


# {
#   "責務": {"test_net_of_versions": "主の版は価格差を引かず、全額の版は引く"},
#   "引数": {},
#   "戻り値": []
# }
def test_net_of_versions():
    taken = xc.take({"AAA": _table([5.0, 10.0, 20.0, -4.0])}, RULE, 60, CFG)
    primary, parts = xc.canonical_net(taken, _model(), 200_000.0, spread_in_price=True)
    full, _ = xc.canonical_net(taken, _model(), 200_000.0, spread_in_price=False)
    np.testing.assert_allclose(primary, [2.0, -12.0])
    np.testing.assert_allclose(full, [-2.0, -16.0])
    assert parts["fee_bp"].tolist() == [6.0, 6.0]


# {
#   "責務": {"test_money_is_yen_over_all_days": "円は取引の無い日も数え、決済の日へ計上する"},
#   "引数": {},
#   "戻り値": []
# }
def test_money_is_yen_over_all_days():
    close = np.array([START + 100, START + DAY + 100])
    out = xc.money(np.array([10.0, -4.0]), close, CFG, 200_000.0)
    assert out["件数"] == 2 and out["日数"] == 10
    assert out["期間の円"] == pytest.approx(120.0)
    assert out["年の円"] == pytest.approx(120.0 / 10 * 365)
    assert out["最悪日の円"] == pytest.approx(-80.0)
    assert out["固定の建玉の最大の落ち込みの円"] == pytest.approx(80.0)


# {
#   "責務": {"test_decision": "固定した合否の3つの区分を返す"},
#   "引数": {"primary": "主の版の(1件bp, t)", "full": "全額の版の(1件bp, t)", "expected": "区分"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("primary", "full", "expected"),
    [
        ((0.0, 3.0), (-1.0, 0.0), "対象外"),
        ((-2.0, -1.0), (-5.0, -3.0), "対象外"),
        ((3.0, 1.0), (1.0, 3.0), "保留"),
        ((3.0, 3.0), (-1.0, -1.0), "保留"),
        ((3.0, 3.0), (1.0, 1.0), "保留"),
        ((3.0, 3.0), (1.0, 2.0), "候補"),
    ],
)
def test_decision(primary, full, expected):
    def row(pair):
        return {"1件の費用後bp": pair[0], "日の円のHACのt値": pair[1]}

    assert xc.decide(row(primary), row(full), 1.65) == expected


# {
#   "責務": {"test_notional_curve_adds_larger_slip": "建玉が大きいほど滑りが増えて1件が下がる"},
#   "引数": {},
#   "戻り値": []
# }
def test_notional_curve_adds_larger_slip():
    taken = xc.take({"AAA": _table([5.0, 10.0, 20.0, -4.0])}, RULE, 60, CFG)
    base = _model()
    model = CostModel(
        fee_oneway_bp=base.fee_oneway_bp,
        spread_bp=base.spread_bp,
        slip_notional=base.slip_notional,
        slip_curves={"AAA": np.array([0.0, 10.0])},
        slip_fallback="AAA",
        carry_rate=0.0,
        carry_hour_jst=6,
    )
    rows = xc.notional_curve(taken, model, CFG, [10_000, 1_000_000])
    assert [r["建玉円"] for r in rows] == [10_000, 1_000_000]
    assert [r["1件の費用後bp"] for r in rows] == pytest.approx([-3.0, -13.0])
    assert rows[0]["期間の円"] == pytest.approx(-6.0)


# {
#   "責務": {"test_choose_uses_selection_period_only": "建玉は選択の期間の円だけで選ぶ"},
#   "引数": {},
#   "戻り値": []
# }
def test_choose_uses_selection_period_only():
    rows = [
        {"建玉円": 1, "日平均円_選択": 5.0, "日平均円_確認": -1.0},
        {"建玉円": 2, "日平均円_選択": 3.0, "日平均円_確認": 9.0},
    ]
    assert xc.choose(rows) == {"建玉円": 1, "日平均円_選択": 5.0, "日平均円_確認": -1.0}
    assert xc.choose([{"建玉円": 1, "日平均円_選択": 0.0, "日平均円_確認": 9.0}]) is None


# {
#   "責務": {"test_compound_shrinks_slip_with_equity": "負けて元手が減ると建玉も減り、滑りも減る"},
#   "引数": {},
#   "戻り値": []
# }
def test_compound_shrinks_slip_with_equity():
    base = _model()
    cfg = {"test_start": "2026-02-01", "test_end": "2026-02-11"}
    n = 40
    taken = {
        "symbol": np.full(n, "AAA"),
        "entry_s": START + np.arange(n) * 20_000,
        "close_s": START + np.arange(n) * 20_000 + 60,
        "pnl_bp": np.full(n, 11.0),
    }

    def with_curve(curve):
        return CostModel(
            fee_oneway_bp=base.fee_oneway_bp,
            spread_bp=base.spread_bp,
            slip_notional=base.slip_notional,
            slip_curves={"AAA": np.array(curve)},
            slip_fallback="AAA",
            carry_rate=0.0,
            carry_hour_jst=6,
        )

    # 建玉20万円の滑りが同じ2つの曲線。片方は建玉が小さいと滑りが減る
    grow = with_curve([1.0, 60.0])
    at_size = float(xc.canonical_net(taken, grow, 200_000.0, True)[1]["slip_bp"].iloc[0])
    flat = with_curve([at_size, at_size])
    a = xc.compound(taken, grow, cfg, 200_000.0)
    b = xc.compound(taken, flat, cfg, 200_000.0)
    assert b["1年後の円_中央"] < 100_000
    assert a["1年後の円_中央"] > b["1年後の円_中央"]
