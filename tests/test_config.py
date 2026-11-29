import re
from pathlib import Path

import pytest

from fx_trader.config import ConfigError, load_config

DEFAULT = Path(__file__).parent.parent / "config" / "default.toml"


# {
#   "責務": {"test_loads_default": "既定の設定を読み込めることを確かめる"},
#   "処理": ["読み込んで、主な値を比べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_loads_default():
    config = load_config(DEFAULT)
    assert config.db_path == Path("data/fx_trader.sqlite3")
    assert "BTC" in config.gmo_crypto_symbols
    assert config.required_days == 730
    assert config.book_db_path == Path("data/book.sqlite3")
    assert (config.book_interval_s, config.book_stale_s) == (10, 30)
    assert config.live_bar_db_path == Path("data/live_bars.sqlite3")


# {
#   "責務": {
#     "test_book_stale_may_equal_the_interval": "板の期限が区切りと同じ設定を認めることを確かめる"
#   },
#   "処理": ["期限を区切りと同じ値にして読み込む"],
#   "引数": {"tmp_path": "作業フォルダ"},
#   "戻り値": []
# }
def test_book_stale_may_equal_the_interval(tmp_path):
    text = DEFAULT.read_text(encoding="utf-8")
    path = tmp_path / "ok.toml"
    path.write_text(text.replace("book_stale_s = 30", "book_stale_s = 10"), encoding="utf-8")
    assert load_config(path).book_stale_s == 10


@pytest.mark.parametrize(
    ("key", "new"),
    [
        ("required_days", ""),
        ("bitflyer_poll_s", "bitflyer_poll_s = 1.0"),
        ("gmo_crypto_poll_s", "gmo_crypto_poll_s = 1.0"),
        ("max_missing_ratio", "max_missing_ratio = 1.5"),
        ("bitflyer_products", "bitflyer_products = []"),
        ("history_days", 'history_days = "2100"'),
        ("fx_holidays", 'fx_holidays = ["13-40"]'),
        ("book_db_path", 'book_db_path = ""'),
        ("book_db_path", ""),
        ("book_interval_s", "book_interval_s = 0"),
        ("book_interval_s", "book_interval_s = 1.5"),
        ("book_interval_s", 'book_interval_s = "10"'),
        ("book_stale_s", "book_stale_s = 9"),
        ("book_stale_s", "book_stale_s = 30.5"),
        ("paper_model_cache_mb", "paper_model_cache_mb = 0"),
        ("paper_model_cache_mb", "paper_model_cache_mb = 1.5"),
    ],
)
# {
#   "責務": "既定の設定の1項目を不正な値にすると、読み込みが失敗することを確かめる",
#   "処理": "項目の行を丸ごと置き換え(銘柄の一覧などの値の変更に左右されない)、読み込む",
#   "引数": ["tmp_path: 作業フォルダ", "key: 置き換える項目", "new: 置き換える行(空なら削除)"],
#   "戻り値": []
# }
def test_rejects_invalid(tmp_path, key, new):
    text, count = re.subn(
        rf"^{key} = .*$", lambda _: new, DEFAULT.read_text(encoding="utf-8"), flags=re.M
    )
    assert count == 1
    path = tmp_path / "bad.toml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(path)


def test_rejects_missing_file(tmp_path):
    with pytest.raises(ConfigError):
        load_config(tmp_path / "none.toml")


# {
#   "責務": {
#     "test_paper_items_may_be_omitted": "仮想取引の項目を省いた設定が読めることを確かめる"
#   },
#   "処理": ["2つの項目の行を除いて読み込み、初期値を比べる"],
#   "引数": {"tmp_path": "作業フォルダ"},
#   "戻り値": []
# }
def test_paper_items_may_be_omitted(tmp_path):
    text = DEFAULT.read_text(encoding="utf-8")
    text, count = re.subn(r"^paper_(db_path|model_cache_mb) = .*$", "", text, flags=re.M)
    assert count == 2
    path = tmp_path / "old.toml"
    path.write_text(text, encoding="utf-8")
    config = load_config(path)
    assert config.paper_db_path == Path("data/paper.sqlite")
    assert config.paper_model_cache_mb == 2000
