"""R30と同じ条件で配分器を並べる道具(scripts/research/risk_budget_like_r30.py)のテスト。"""

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "research" / "risk_budget_like_r30.py"


def _module():
    spec = importlib.util.spec_from_file_location("risk_budget_like_r30", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_variant_changes_only_caps_and_budget_without_touching_the_original():
    cfg = {
        "budget": {"day_budget_jpy": 5000, "capital_jpy": 100000},
        "virtual": {"carry_leverage_cap": 2.0, "settlement_leverage_cap": 10.0, "start": "x"},
    }
    out = _module().variant(cfg, 1.0, 20.0, 7500)
    assert out["budget"] == {"day_budget_jpy": 7500, "capital_jpy": 100000}
    assert out["virtual"] == {
        "carry_leverage_cap": 1.0,
        "settlement_leverage_cap": 20.0,
        "start": "x",
    }
    assert cfg["budget"]["day_budget_jpy"] == 5000
    assert cfg["virtual"]["carry_leverage_cap"] == 2.0


def test_rows_run_every_combination_and_keep_both_cost_versions():
    seen = []

    def account(cfg, r27, carry, settle):
        seen.append((cfg["virtual"]["carry_leverage_cap"], cfg["budget"]["day_budget_jpy"]))
        one = {"年の円": 1.0}
        pair = {"主の版": one, "辛い版": one}
        return {
            "版": {"共有の口座": pair, "探索: 決済日を先にする共有": pair},
            "キャリーの平均の建玉": 2.0,
            "決済日の平均の建玉(共有)": 3.0,
        }

    cfg = {"budget": {"day_budget_jpy": 0}, "virtual": {}}
    out = _module().rows(account, cfg, {}, None, None, [(1.0, 10.0), (2.0, 20.0)], [5000, None])
    assert len(seen) == 4 and (2.0, 5000) in seen
    assert (1.0, _module().NO_BUDGET) in seen
    assert len(out) == 8
    assert {row["順"] for row in out} == {"共有の口座", "探索: 決済日を先にする共有"}
    assert out[-1]["日の予算円"] is None
    assert out[0]["主の版"] == {"年の円": 1.0} and out[0]["辛い版"] == {"年の円": 1.0}
