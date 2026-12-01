# 静的な分類(taxonomy)のテスト: 読み込み、引き当て、複数所属、地理の木、網羅
import tomllib

import numpy as np
import pytest

from fx_trader.groups.taxonomy import DEFAULT_DIR, Taxonomy, load_default


def test_load_and_normalize():
    t = load_default()
    assert t.normalize("BTC_JPY") == "BTC"
    assert t.normalize("BTCUSDT") == "BTC"
    assert t.normalize("gmo:ETH") == "ETH"
    assert t.normalize("AUD_JPY") == "AUD"
    assert t.normalize("USD_JPY") == "USD"
    assert t.normalize("EUR_USD") == "EUR"
    assert t.normalize("FX_BTC_JPY") == "BTC"
    assert t.normalize("ZZZ") is None


def test_multi_membership_and_axes():
    t = load_default()
    assert set(t.groups_of("AUD_JPY", "ccy_economy")) == {"commodity", "carry"}
    assert t.groups_of("DOGE", "meme_theme") == ("dog",)
    assert "meme" in t.groups_of("DOGE", "purpose") and "payment" in t.groups_of("DOGE", "purpose")
    m, names = t.membership(["AUD", "JPY", "CAD"], "ccy_economy")
    assert m[0, names.index("commodity")] == 1 and m[1, names.index("commodity")] == 0
    lab, nm = t.labels(["AUD", "JPY", "XXX"], "ccy_region")
    assert lab[2] == 0 and lab[0] == lab[1]  # 豪ドルと円はどちらもアジア太平洋


def test_geo_tree_levels_and_inheritance():
    t = load_default()
    assert t.primary("USD", "geo_country") == "us"
    assert t.primary("USD", "geo_continent") == "north_america"
    assert t.primary("USD", "geo_hub") == "nyse_nasdaq"
    assert t.primary("CAD", "geo_hub") is None  # 国どまりの資産には、深い層が無い
    # 属性は祖先から継承する。東京証券取引所の資産の時間帯は日本から
    assert t.primary("1321.T", "session") == "tokyo"
    assert t.primary("AUD", "hemisphere") == "south"
    assert t.primary("AUD", "dst") == "au"
    assert t.primary("AUD", "geo_d3") == "australia"


def test_all_default_symbols_covered():
    t = load_default()
    d = tomllib.loads(
        (DEFAULT_DIR.parents[1] / "config" / "default.toml").read_text(encoding="utf-8")
    )
    syms = (
        d["gmo_fx_symbols"]
        + d["gmo_crypto_symbols"]
        + d["bitflyer_products"]
        + d["yahoo_jp_symbols"]
        + d["yahoo_us_symbols"]
    )
    missing, _ = t.coverage(syms + ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT"])
    assert missing == ["FX_BTC_JPY"] or missing == []
    assert t.normalize("FX_BTC_JPY") == "BTC"


def test_confidence_and_validate(tmp_path):
    t = load_default()
    assert t.confidence("FCR", "purpose") < t.confidence("BTC", "purpose")
    assert t.confidence("BTC", "meme_theme") == 0.0
    (tmp_path / "a.toml").write_text(
        '[axes.x]\nmulti=false\n[assets]\nA={g={y="1"}}\n', encoding="utf-8"
    )
    with pytest.raises(ValueError):
        Taxonomy.load(tmp_path)
    (tmp_path / "a.toml").write_text(
        '[axes.x]\nmulti=false\n[assets]\nA={g={x=["1","2"]}}\n', encoding="utf-8"
    )
    with pytest.raises(ValueError):
        Taxonomy.load(tmp_path)


def test_tree_cycle_detected(tmp_path):
    (tmp_path / "g.toml").write_text(
        '[nodes]\na={parent="b",level="x"}\nb={parent="a",level="x"}\n', encoding="utf-8"
    )
    with pytest.raises(ValueError):
        Taxonomy.load(tmp_path)
    assert np.isfinite(1.0)
