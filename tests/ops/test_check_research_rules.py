"""調査の決まりの静的検査が、実際に起きた失敗の形を見つけることを確かめます。"""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _mod():
    spec = importlib.util.spec_from_file_location(
        "check_research_rules", ROOT / "scripts" / "ops" / "check_research_rules.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rules(source: str) -> list[str]:
    return [f.rule for f in _mod().check_source(source, "x.py")]


# {
#   "責務": {"test_bars_query_without_price_type": "足の表を読むSQLに価格の種類がなければ指摘する"},
#   "引数": {},
#   "戻り値": []
# }
def test_bars_query_without_price_type():
    bad = 'q = "select close from bars where source=? "\\\n    "and symbol=?"\n'
    good = "q = \"select close from bars where symbol=? and price_type='trade'\"\n"
    fstring = 'q = f"select close FROM bars where symbol={s}"\n'
    assert _rules(bad) == ["bars-price-type"]
    assert _rules(good) == []
    assert _rules(fstring) == ["bars-price-type"]
    daily = """q = "select close from bars where source='yahoo_1d' and symbol=?"  """
    assert _rules(daily) == []


# {
#   "責務": {"test_marker_allows_query": "理由を書いた印がある行は指摘しない"},
#   "引数": {},
#   "戻り値": []
# }
def test_marker_allows_query():
    src = 'q = "select max(start_ms) from bars"  # rules: price_type不要(件数だけ)\n'
    assert _rules(src) == []


# {
#   "責務": {"test_multiple_testing_result_needs_key": "多重検定の戻り値を鍵なしで使うと指摘する"},
#   "引数": {},
#   "戻り値": []
# }
def test_multiple_testing_result_needs_key():
    bad = "keep = benjamini_hochberg(p, 0.1)\nfor k in keep:\n    pass\n"
    good = 'keep = benjamini_hochberg(p, 0.1)["reject"]\n'
    later = 'res = holm(p)\nx = res["adj_p"]\n'
    assert _rules(bad) == ["multiple-testing-key"]
    assert _rules(good) == []
    assert _rules(later) == []
    pair = "\n".join(["bh, by = holm(p), holm(q)", 'x = (bh["reject"], by["adj_p"])'])
    assert _rules(pair) == []


# {
#   "責務": {"test_baseline_allows_existing_only": "基準の数までは許し、超えた分を指摘する"},
#   "引数": {},
#   "戻り値": []
# }
def test_baseline_allows_existing_only():
    m = _mod()
    found = m.check_source('a = "select 1 from bars"\nb = "select 2 from bars"\n', "x.py")
    assert len(m.new_findings(found, {("x.py", "bars-price-type"): 2})) == 0
    assert len(m.new_findings(found, {("x.py", "bars-price-type"): 1})) == 1
    assert len(m.new_findings(found, {})) == 2


# {
#   "責務": {"test_src_does_not_import_scripts": "本体はscriptsの道具を読み込まない"},
#   "引数": {},
#   "戻り値": []
# }
def test_src_does_not_import_scripts():
    assert _mod().reverse_imports(ROOT) == []


# {
#   "責務": {"test_hardcoded_cost_constant":
#     "費用の定数の数の決め打ちを指摘し、正本の部品と印のある行は許す"},
#   "引数": {},
#   "戻り値": []
# }
def test_hardcoded_cost_constant():
    assert _rules("COST_BP = 2.0\n") == ["hardcoded-cost"]
    assert _rules('SPREAD_BP = {"BTC": 2.7}\n') == ["hardcoded-cost"]
    assert _rules("CRYPTO_COST_BP: float = 12\n") == ["hardcoded-cost"]
    assert _rules('COST_BP = {"cr": -2.0}\n') == ["hardcoded-cost"]
    assert _rules("SLIP_BP = load_slip()\n") == []
    assert _rules("THRESHOLD_BP = 24.0\n") == []
    assert _rules("COST_BP = 2.0  # rules: 固定した前向きの条件\n") == []
    inside = _mod().check_source("COST_BP = 2.0\n", "src/fx_trader/costs/x.py")
    assert inside == []


# {
#   "責務": {"test_design_gate_needs_yen": "合否の節に円の指標が無い設計書を指摘する"},
#   "引数": {},
#   "戻り値": []
# }
def test_design_gate_needs_yen():
    mod = _mod()
    bad = "# 設計\n\n## 合否\n\n- 大きさの誤差が基準より小さいこと。\n\n## 次\n\n- 元手10万円。\n"
    good = "# 設計\n\n## 合否\n\n- 元手10万円の全期間で、終わりの円が正です。\n\n## 次\n"
    no_gate = "# 設計\n\n## 構成\n\n- 円の話はここ。\n"
    assert [f.rule for f in mod.check_design(bad, "d.md")] == ["design-earnings-gate"]
    assert mod.check_design(good, "d.md") == []
    assert mod.check_design(no_gate, "d.md") == []
