"""発見期間だけで方法を選び、確認期間では選んだ方法だけを評価する配線のテスト。合成の小さな行だけを使い、実データは読まない。"""
# ruff: noqa: E501

import pytest

from fx_trader.trading.stage_a_aggregate import Opinion, aggregate, candidate_specs
from fx_trader.trading.stage_a_discovery import (
    DiscoveryBoundaryError,
    DiscoveryRow,
    best_on_discovery,
)
from fx_trader.trading.stage_a_run_discovery import (
    ConfirmBoundaryError,
    choose_on_discovery,
    evaluate_on_confirm,
    select_then_confirm,
)
from fx_trader.trading.stage_a_split import confirm_end_ms, discovery_end_ms

# fit不要の候補だけに絞る(合成データにfitを作らない)
SPECS = [
    s for s in candidate_specs() if s.name in ("mean", "median", "majority")
] or candidate_specs()[:6]


def row(t, real, xs=(3.0, 2.0, -1.0)):
    ops = [Opinion(pid=f"p{i}", x=x, t_avail=t) for i, x in enumerate(xs)]
    return DiscoveryRow(t_decide=t, t_exit=t + 1, opinions=ops, realized_bp=real, cost_bp=0.5)


def disc_rows():
    end = discovery_end_ms("fx")
    return [row(end - 1000 * (i + 2), r) for i, r in enumerate([5.0, -2.0, 4.0, 3.0])]


def conf_rows(sign=-1.0):
    end = discovery_end_ms("fx")
    return [row(end + 1000 * (i + 1), sign * r) for i, r in enumerate([6.0, 1.0, 7.0])]


def _total(asset, key, rows):
    spec = next(s for s in SPECS if s.key == key)
    tot = 0.0
    for r in rows:
        d = aggregate(r.opinions, spec, r.t_decide, {})
        if d.enter:
            tot += d.side * r.realized_bp - r.cost_bp
    return tot


def test_choice_independent_of_confirm_rows():
    # (a) 確認期間の行が入力にあっても選択は変わらない(確認の行は拒否されるので、発見の行だけで選ぶ)
    base = disc_rows()
    k0 = choose_on_discovery("fx", base, specs=SPECS)
    assert k0 is not None
    for c in (conf_rows(1.0), conf_rows(-1.0)):
        with pytest.raises(DiscoveryBoundaryError):
            choose_on_discovery("fx", [*base, *c], specs=SPECS)
        # 確認の値を変えても、渡した発見の行が同じなら選択は同じ
        assert choose_on_discovery("fx", list(base), specs=SPECS) == k0
    assert k0[0] == best_on_discovery("fx", base, specs=SPECS)


def test_boundary_row_raises():
    # (b) 境界ちょうど以降の行は拒否する
    end = discovery_end_ms("fx")
    with pytest.raises(DiscoveryBoundaryError):
        choose_on_discovery("fx", [row(end, 1.0)], specs=SPECS)
    with pytest.raises(DiscoveryBoundaryError):
        choose_on_discovery("fx", [row(end - 1, 1.0)], specs=SPECS)  # 決済が境界


def test_confirm_uses_only_chosen_method():
    # (c) 確認の結果は、発見で選んだ方法だけで計算する(確認で最良の方法には乗り換えない)
    d, c = disc_rows(), conf_rows(-1.0)
    out = select_then_confirm("fx", d, c, specs=SPECS)
    key = out["chosen"]
    assert key == choose_on_discovery("fx", d, specs=SPECS)[0]
    assert out["confirm_bp"] == pytest.approx(_total("fx", key, c))
    # 確認で最良の方法と選んだ方法の成績が違う局面でも、乗り換えない
    best_confirm = max(_total("fx", s.key, c) for s in SPECS)
    assert out["confirm_bp"] <= best_confirm
    assert out["confirm_bp"] == pytest.approx(evaluate_on_confirm("fx", key, c, specs=SPECS))


def test_confirm_rows_must_be_confirm_period():
    end = discovery_end_ms("fx")
    key = choose_on_discovery("fx", disc_rows(), specs=SPECS)[0]
    with pytest.raises(ConfirmBoundaryError):
        evaluate_on_confirm("fx", key, [row(end - 5000, 1.0)], specs=SPECS)
    with pytest.raises(ConfirmBoundaryError):
        evaluate_on_confirm("fx", key, [row(confirm_end_ms(), 1.0)], specs=SPECS)


def test_no_candidates_returns_none():
    assert choose_on_discovery("fx", disc_rows(), specs=[]) is None


# {
#   "責務": {"test_unknown_key_raises_key_error": "候補に無いkeyの評価がKeyErrorになること"},
#   "処理": ["存在しないkeyでevaluate_on_confirmを呼びKeyErrorを確かめる"],
#   "引数": [],
#   "戻り値": []
# }
def test_unknown_key_raises_key_error():
    with pytest.raises(KeyError):
        evaluate_on_confirm("fx", "no-such-key", conf_rows(), specs=SPECS)
