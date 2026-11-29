import json
from pathlib import Path

from modes_data import D0, SYMBOL, at, cfg, change, open_every_day, results, winning_trades

from fx_trader.cli import main
from fx_trader.ledger.journal import save
from fx_trader.ledger.records import ModeChange
from fx_trader.market_hours import is_open
from fx_trader.modes.manager import ModeManager
from fx_trader.modes.market_days import market_open_days
from fx_trader.modes.promotion import ModeData
from fx_trader.modes.review import review_bundle, write_review
from fx_trader.modes.state import make_reason, restore
from fx_trader.modes.status import describe
from fx_trader.storage import Store

MODEL = change(at(D0, 1), "all", "evaluation", make_reason("model", ["v1|same"]))
STOP = [
    change(at(D0, 2), "all", "practice", make_reason("approve")),
    change(at(D0, 2), SYMBOL, "practice", make_reason("approve")),
    change(at(D0 + 1, 5), SYMBOL, "evaluation", make_reason("stop", ["S1"], "直近30件の正解率")),
]


def test_open_days_skip_the_fx_weekend_but_not_crypto():
    # 2026-11-30(月)の取引日がD0。土曜(D0+5)と日曜(D0+6)の取引日は、FXは閉じている
    fx = market_open_days({"USD_JPY": "gmo_fx"}, ())
    assert fx("USD_JPY", D0, D0 + 7) == [D0, D0 + 1, D0 + 2, D0 + 3, D0 + 4, D0 + 7]
    crypto = market_open_days({"BTC": "gmo_crypto", "BTC_JPY": "bitflyer"}, ())
    assert crypto("BTC", D0, D0 + 7) == list(range(D0, D0 + 8))
    assert crypto("BTC_JPY", D0 + 5, D0 + 6) == [D0 + 5, D0 + 6]
    assert fx("USD_JPY", D0 + 3, D0 + 2) == []
    assert is_open("gmo_fx", at(D0 + 4, 1), ()) is True


def test_describe_lists_every_scope_with_reasons_and_blocks():
    state = restore([MODEL, *STOP])
    lines = describe(state)
    assert lines[0].startswith("全体: 実践")
    joined = "\n".join(lines)
    assert f"{SYMBOL}: 評価" in joined and "S1" in joined and "承認済み" in joined
    assert describe(restore([]))[0].startswith("全体: 評価")


def test_describe_warns_when_the_history_was_unreadable():
    state = restore([change(at(D0), SYMBOL, "practice", "壊れた理由")])
    assert any("読めない" in line for line in describe(state))


def test_review_bundle_has_reasons_trades_metrics_config_and_model(tmp_path):
    with Store(tmp_path / "fx.sqlite3") as store:
        save(store, [MODEL, *STOP])
        manager = ModeManager.open(store, cfg(), [SYMBOL])
        trades = winning_trades(range(D0 + 2, D0 + 4)) + winning_trades([D0 + 2], account="real")
        data = ModeData(trades, results(D0 + 1, 6, 4), open_every_day())
        body = review_bundle(manager, SYMBOL, at(D0 + 5, 0), data)
        path = write_review(tmp_path / "reports" / "review", manager, SYMBOL, at(D0 + 5, 0), data)
    assert body["scope"] == SYMBOL and body["mode"] == "evaluation"
    assert body["reasons"] == ["S1"] and body["model_version"] == "v1"
    assert body["stops"] and body["config"]["g1_loss_yen"] == 100_000
    assert len(body["trades"]) == 30 and {t["account"] for t in body["trades"]} == {
        "virtual",
        "real",
    }
    assert set(body["trade_metrics"]) == {"virtual", "real"}
    assert body["trade_metrics"]["virtual"]["count"] == 20
    assert body["direction"]["count"] == 10
    assert path.parent == tmp_path / "reports" / "review"
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["scope"] == SYMBOL
    text = path.read_text(encoding="utf-8").lower()
    assert "api_key" not in text and "secret" not in text


def test_modes_command_prints_the_saved_state(tmp_path, capsys):
    db = tmp_path / "data" / "fx.sqlite3"
    config = tmp_path / "config.toml"
    source = Path(__file__).parent.parent.parent / "config" / "default.toml"
    text = source.read_text(encoding="utf-8").replace(
        'db_path = "data/fx_trader.sqlite3"', f'db_path = "{db.as_posix()}"'
    )
    config.write_text(text, encoding="utf-8")
    with Store(db) as store:
        save(store, [MODEL, *STOP])
    assert main(["--config", str(config), "modes"]) == 0
    out = capsys.readouterr().out
    assert "全体: 実践" in out and f"{SYMBOL}: 評価" in out


def test_the_modes_command_shows_each_account_separately(tmp_path, capsys):
    db = tmp_path / "fx.sqlite3"
    config = tmp_path / "config.toml"
    source = Path(__file__).parent.parent.parent / "config" / "default.toml"
    text = source.read_text(encoding="utf-8").replace(
        'db_path = "data/fx_trader.sqlite3"', f'db_path = "{db.as_posix()}"'
    )
    config.write_text(text, encoding="utf-8")
    reason = make_reason("emergency", ["user_stop"], "停止")
    with Store(db) as store:
        save(store, [ModeChange(at(D0, 1), "all", "emergency", reason, "trend-01"), MODEL])
    assert main(["--config", str(config), "modes"]) == 0
    out = capsys.readouterr().out
    assert "[main]" in out and "[trend-01]" in out
    assert out.index("[main]") < out.index("[trend-01]")
    assert "全体: 緊急停止" in out and "全体: 評価" in out
