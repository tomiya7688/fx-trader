import pytest

from fx_trader.allocation.config import AllocationConfig, kind_of, load_allocation_config
from fx_trader.config import ConfigError


def test_defaults_are_valid_and_kind_lookup_uses_name_and_default():
    config = AllocationConfig(kinds={"fx": ("USD_JPY",), "crypto": ("BTC",)})
    assert kind_of("USD_JPY", config) == "fx"
    assert kind_of("BTC", config) == "crypto"
    assert kind_of("7203", config) == "other"
    # 取引先の接頭辞付きの名前は、接頭辞を除いて探す
    assert kind_of("gmo_crypto:BTC", config) == "crypto"


@pytest.mark.parametrize(
    "changes",
    [
        {"review_days": 0},
        {"lookback_days": 0},
        {"half_life_days": 0.0},
        {"half_life_days": float("nan")},
        {"prior_count": -1.0},
        {"prior_pnl_yen": 0.0},
        {"pnl_weight": -0.1},
        {"pnl_weight": 0.0, "accuracy_weight": 0.0},
        {"min_count": 0},
        {"smoothing": 0.0},
        {"smoothing": 1.1},
        {"initial_share": 1.5},
        {"probation_share": -0.1},
        {"probation_total": 1.5},
        {"symbol_share": 0.0},
        {"default_kind_cap": 1.1},
        {"kind_caps": {"fx": 0.0}},
        {"kinds": {"fx": ("A",), "crypto": ("A",)}},
        {"account": "nowhere"},
        {"account_id": "Bad Id"},
    ],
)
def test_out_of_range_values_are_rejected(changes):
    with pytest.raises(ConfigError):
        AllocationConfig(**changes)


def test_load_reads_tables_and_rejects_unknown_keys(tmp_path):
    path = tmp_path / "a.toml"
    path.write_text(
        "[allocation]\nreview_days = 3\n\n[allocation.kinds]\nstock = ['7203']\n"
        "\n[allocation.kind_caps]\nstock = 0.2\n",
        encoding="utf-8",
    )
    config = load_allocation_config(path)
    assert config.review_days == 3
    assert kind_of("7203", config) == "stock"
    assert config.kind_caps == {"stock": 0.2}
    path.write_text("[allocation]\nunknown = 1\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_allocation_config(path)
    with pytest.raises(ConfigError):
        load_allocation_config(tmp_path / "missing.toml")


def test_account_id_is_read_from_the_file_and_defaults_to_no_filter(tmp_path):
    path = tmp_path / "a.toml"
    path.write_text("[allocation]\naccount_id = 'trend-01'\n", encoding="utf-8")
    assert load_allocation_config(path).account_id == "trend-01"
    assert AllocationConfig().account_id is None


@pytest.mark.parametrize(
    "text",
    [
        # kind_caps の値が数でない。ValueError ではなく ConfigError にする
        '[allocation.kind_caps]\nstock = "abc"\n',
        # kinds が表でない。AttributeError ではなく ConfigError にする
        "[allocation]\nkinds = 3\n",
    ],
)
def test_wrong_value_types_in_tables_raise_config_error(tmp_path, text):
    path = tmp_path / "bad.toml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError):
        load_allocation_config(path)
