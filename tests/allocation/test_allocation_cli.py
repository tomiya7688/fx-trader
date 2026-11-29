from pathlib import Path

from alloc_data import D0, at, trades

from fx_trader.allocation.config import load_allocation_config
from fx_trader.cli import main
from fx_trader.ledger.journal import save
from fx_trader.storage import Store

ROOT = Path(__file__).parent.parent.parent
NOW = at(D0 + 30, 0)


def make_config(tmp_path):
    db = tmp_path / "data" / "fx.sqlite3"
    text = (ROOT / "config" / "default.toml").read_text(encoding="utf-8")
    path = tmp_path / "config.toml"
    path.write_text(
        text.replace('db_path = "data/fx_trader.sqlite3"', f'db_path = "{db.as_posix()}"'),
        encoding="utf-8",
    )
    return path, db


def test_default_allocation_config_loads():
    config = load_allocation_config(ROOT / "config" / "allocation.toml")
    assert config.review_days >= 1
    assert "USD_JPY" in config.kinds["fx"]


def test_allocation_command_reviews_and_then_shows_saved_ranking(tmp_path, capsys):
    config, db = make_config(tmp_path)
    allocation = ROOT / "config" / "allocation.toml"
    with Store(db) as store:
        save(store, trades("BTC", 100, 20, D0 + 29) + trades("ETH", -80, 20, D0 + 29))
    base = ["--config", str(config), "allocation", "--allocation-config", str(allocation)]
    assert main(base, now_ms=NOW) == 0
    assert "見直しの記録がありません" in capsys.readouterr().out
    assert main([*base, "--review"], now_ms=NOW) == 0
    reviewed = capsys.readouterr().out
    assert "BTC" in reviewed and "ETH" in reviewed
    assert main(base, now_ms=NOW + 3_600_000) == 0
    shown = capsys.readouterr().out
    assert shown.index("BTC") < shown.index("ETH")
    assert "除外" in shown


def test_bad_allocation_config_exits_with_1(tmp_path, capsys):
    config, _ = make_config(tmp_path)
    bad = tmp_path / "allocation.toml"
    bad.write_text("[allocation]\nreview_days = 0\n", encoding="utf-8")
    code = main(["--config", str(config), "allocation", "--allocation-config", str(bad)])
    assert code == 1
    assert "review_days" in capsys.readouterr().err
