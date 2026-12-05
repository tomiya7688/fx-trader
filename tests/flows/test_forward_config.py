import tomllib
from pathlib import Path

import pytest

CONFIGS = sorted((Path(__file__).parents[2] / "config").glob("flow_xlag_forward*.toml"))


# {
#   "責務": {"test_group_symbols_are_listed": "束の銘柄と判定の束が設定にそろうことを確かめる"},
#   "処理": ["束の銘柄が[[symbols]]の追随側にあるか調べる", "判定の束の定義があるか調べる"],
#   "引数": {"path": "前向きの設定のファイル"},
#   "戻り値": [],
#   "補足": ["測定の処理は一覧に無い銘柄を黙って飛ばすため、設定の側で防ぎます"]
# }
@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_group_symbols_are_listed(path: Path) -> None:
    setup = tomllib.loads(path.read_text(encoding="utf-8"))
    listed = {item["follow"] for item in setup["symbols"]}
    for name, grid in setup["groups"].items():
        missing = set(grid.get("symbols", [])) - listed
        assert not missing, f"{name}: [[symbols]]に無い銘柄 {sorted(missing)}"
    assert setup["judge"]["group"] in setup["groups"]


# {
#   "責務": {"test_late_entry_rules_are_preregistered": "遅らせた版の登録を確かめる"},
#   "引数": [],
#   "戻り値": []
# }
def test_late_entry_rules_are_preregistered() -> None:
    path = Path(__file__).parents[2] / "config" / "flow_frozen.toml"
    rules = {r["name"]: r for r in tomllib.loads(path.read_text(encoding="utf-8"))["frozen"]}
    base = rules["settle_fix_sell"]
    for name, entry in (("settle_fix_sell_30s", 30), ("settle_fix_sell_60s", 60)):
        late = rules[name]
        assert late["entry_s"] == entry
        assert late["latencies_ms"] == [0]
        assert late["registered"] == "2026-12-05"
        skip = {"name", "registered", "entry_s", "latencies_ms"}
        assert {k: v for k, v in late.items() if k not in skip} == {
            k: v for k, v in base.items() if k not in skip
        }
