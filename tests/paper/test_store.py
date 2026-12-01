import re
import sqlite3
from contextlib import closing
from decimal import Decimal
from pathlib import Path

import pytest

from fx_trader.config import load_config
from fx_trader.models import MINUTE_MS, Bar
from fx_trader.paper import store as paper_store
from fx_trader.paper.store import (
    ConflictError,
    PaperStore,
    Row,
    SchemaError,
    open_market_readonly,
)
from fx_trader.storage import Store

DEFAULT_TOML = Path(__file__).resolve().parents[2] / "config" / "default.toml"
DAY = 20_000


# {
#   "責務": {"order_row": "建ての注文の行を作る"},
#   "処理": ["必須の項目に、指定の値を足す"],
#   "引数": {"changes": "置き換える項目"},
#   "戻り値": {"row": "ordersの行"}
# }
def order_row(**changes):
    values = {
        "account": "judge",
        "version": "v1",
        "pred_ms": 600_000,
        "kind": "open",
        "source": "gmo_fx",
        "symbol": "USD_JPY",
        "direction": 1,
        "type": "market",
        "signal_price": Decimal("150.001"),
        "quantity": Decimal("100"),
        "amount": Decimal("15000.1"),
        "margin": Decimal("15000.1"),
        "risk": Decimal("12.3456789012345678"),
        "rate": Decimal("1"),
        "first_ms": 660_000,
        "expires_ms": 720_000,
        "release_ms": 660_000,
        "stop_width": Decimal("0.5"),
        "target_offset": Decimal("0"),
        "horizon_min": 15,
        "asset": "USD_JPY",
        "grp": "group0",
        "sized_by": "risk",
    }
    return Row("orders", values | changes)


# {
#   "責務": {"event_row": "注文の状態の行を作る"},
#   "処理": ["判定の口座の行にする"],
#   "引数": {"status": "状態", "ts_ms": "時刻", "changes": "置き換える項目"},
#   "戻り値": {"value": "行"}
# }
def event_row(status, ts_ms, **changes):
    values = {
        "account": "judge",
        "version": "v1",
        "pred_ms": 600_000,
        "kind": "open",
        "ts_ms": ts_ms,
        "status": status,
    }
    return Row("order_events", values | changes)


# {
#   "責務": {"trade_row": "取引の行を作る"},
#   "処理": ["指定の損益の行にする"],
#   "引数": {"pnl": "損益", "exit_day": "決済の取引日", "pred_ms": "予測の時刻"},
#   "戻り値": {"value": "行"}
# }
def trade_row(pnl, exit_day=DAY, pred_ms=600_000):
    return Row(
        "trades",
        {
            "account": "judge",
            "version": "v1",
            "pred_ms": pred_ms,
            "source": "gmo_fx",
            "symbol": "USD_JPY",
            "direction": 1,
            "quantity": Decimal("100"),
            "entry_ms": 660_000,
            "exit_ms": 720_000,
            "entry_price": Decimal("150.0"),
            "exit_price": Decimal("151.0"),
            "fee_yen": Decimal("0.6"),
            "pnl_yen": pnl,
            "reason": "horizon",
            "exit_day": exit_day,
        },
    )


# {
#   "責務": {"progress_row": "進み具合の行を作る"},
#   "処理": ["指定の分の行にする"],
#   "引数": {"minute_ms": "分の開始", "live": "起動の後なら1", "cursors": "足の位置"},
#   "戻り値": {"value": "行"}
# }
def progress_row(minute_ms, live=1, cursors=None):
    return Row("progress", {"minute_ms": minute_ms, "live": live, "cursors": cursors or {}})


# {
#   "責務": {"count": "表の行の数を返す"},
#   "処理": ["数える"],
#   "引数": {"path": "ファイルの場所", "table": "表の名前"},
#   "戻り値": {"value": "件数"}
# }
def count(path, table):
    with closing(sqlite3.connect(path)) as db:
        return db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


# {
#   "責務": {"paper": "一時の記録を開く"},
#   "処理": ["開いて渡し、閉じる"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": {"value": "記録"}
# }
@pytest.fixture
def paper(tmp_path):
    with PaperStore(tmp_path / "paper.sqlite") as value:
        yield value


# {
#   "責務": {"start": "実行を1件始める"},
#   "処理": ["開始を記録する"],
#   "引数": {"paper": "仮想取引の記録"},
#   "戻り値": {"value": "実行の番号"}
# }
def start(paper):
    return paper.start_run(1, "0.1.0", {"budget": 100000})


# {
#   "責務": {"test_tables_have_no_update_or_delete": "保存の部品に更新と削除がないことを確認する"},
#   "処理": ["ソースの中の更新と削除の語を探す"],
#   "引数": {},
#   "戻り値": []
# }
def test_tables_have_no_update_or_delete():
    source = Path(paper_store.__file__).read_text(encoding="utf-8")
    assert not re.search(r"\b(UPDATE|DELETE|REPLACE INTO|OR REPLACE|DROP)\b", source)
    assert not re.search(r"(?i)\bdelete\s+from\b|\bupdate\s+\w+\s+set\b", source)


# {
#   "責務": {"test_append_is_atomic": "途中で失敗すると、行も進み具合も残らないことを確認する"},
#   "処理": ["知らない列を持つ行を混ぜて書く", "両方の表が空か調べる"],
#   "引数": {"paper": "保存先", "tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_append_is_atomic(paper, tmp_path):
    run = start(paper)
    rows = [progress_row(60_000), order_row(), order_row(version="v2", unknown=1)]
    with pytest.raises(ValueError):
        paper.append(run, rows)
    assert count(tmp_path / "paper.sqlite", "orders") == 0
    assert count(tmp_path / "paper.sqlite", "progress") == 0
    assert paper.last_progress() is None


# {
#   "責務": {"test_replay_is_idempotent": "同じ行は無視し、違う内容は失敗になることを確認する"},
#   "処理": ["2回書いて件数を調べ、内容を変えて書く"],
#   "引数": {"paper": "仮想取引の記録", "tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_replay_is_idempotent(paper, tmp_path):
    rows = [order_row(), event_row("pending", 600_000), trade_row(Decimal("99.4"))]
    rows.append(progress_row(60_000, cursors={"gmo_fx:USD_JPY": 0}))
    paper.append(start(paper), rows)
    # 別の実行でも、同じ内容は無視する
    paper.append(start(paper), rows)
    for table in ("orders", "order_events", "trades", "progress"):
        assert count(tmp_path / "paper.sqlite", table) == 1
    changed = [progress_row(120_000), order_row(quantity=Decimal("200"))]
    with pytest.raises(ConflictError):
        paper.append(start(paper), changed)
    assert paper.last_progress() == 60_000


# {
#   "責務": {"test_money_roundtrip_is_exact": "金額が同じDecimalに戻ることを確認する"},
#   "処理": ["長い桁の値を書いて読む"],
#   "引数": {"paper": "仮想取引の記録"},
#   "戻り値": []
# }
def test_money_roundtrip_is_exact(paper):
    value = Decimal("-1234567.890123456789012345")
    paper.append(
        start(paper),
        [
            Row(
                "daily",
                {
                    "account": "judge",
                    "day": DAY,
                    "status": "ok",
                    "start_balance_yen": Decimal("100000"),
                    "realized_yen": value,
                    "trades": 1,
                    "close_all_ms": 1,
                },
            ),
            trade_row(value),
        ],
    )
    (row,) = paper.daily("judge", DAY, DAY)
    assert row["realized_yen"] == value
    assert row["start_balance_yen"] == Decimal("100000")
    assert paper.open_state("judge").realized == {DAY: value}
    assert paper.daily("judge", DAY + 1, DAY + 2) == []
    # 評価と費用の行がない日の損益は、確定損益と同じ
    assert paper.day_pnls("judge", DAY, DAY + 2) == {DAY: value}


# {
#   "責務": {"test_float_money_is_refused": "小数の金額を拒むことを確認する"},
#   "処理": ["小数の損益を書く"],
#   "引数": {"paper": "仮想取引の記録"},
#   "戻り値": []
# }
def test_float_money_is_refused(paper):
    with pytest.raises(ValueError):
        paper.append(start(paper), [trade_row(1.5)])


# {
#   "責務": {
#     "test_open_state_is_rebuilt_from_appended_rows": "追記から状態が組み立つことを確認する"
#   },
#   "処理": ["各状態の注文を書いて読む"],
#   "引数": {"paper": "仮想取引の記録"},
#   "戻り値": []
# }
def test_open_state_is_rebuilt_from_appended_rows(paper):
    rows = [
        # 待ちの注文
        order_row(version="wait", first_ms=660_000),
        event_row("pending", 600_000, version="wait"),
        # 建玉
        order_row(version="held"),
        event_row("pending", 600_000, version="held"),
        event_row("filled", 660_000, version="held", price=Decimal("150.5")),
        # 決済した注文
        order_row(version="v1"),
        event_row("filled", 660_000, price=Decimal("150.5")),
        trade_row(Decimal("-10.5")),
        # 建てなかった合図と、取消した注文(枠はまだ返していない)
        order_row(version="skip", quantity=None),
        event_row("rejected", 600_000, version="skip", reason="lot"),
        order_row(version="gone", release_ms=900_000),
        event_row("cancelled", 660_000, version="gone", reason="gap"),
        order_row(version="old", release_ms=60_000),
        event_row("cancelled", 660_000, version="old", reason="gap"),
        progress_row(660_000, cursors={"gmo_fx:USD_JPY": 660_000}),
    ]
    paper.append(start(paper), rows)
    state = paper.open_state("judge")
    assert [order["version"] for order in state.pending] == ["wait"]
    (held,) = state.positions
    assert held["version"] == "held"
    assert held["entry_ms"] == 660_000
    assert held["entry_price"] == Decimal("150.5")
    assert held["quantity"] == Decimal("100")
    assert [order["version"] for order in state.cancelled] == ["gone"]
    assert state.realized == {DAY: Decimal("-10.5")}
    assert state.trade_counts == {DAY: 1}
    assert paper.open_accounts() == ["judge"]
    assert paper.last_cursors() == {"gmo_fx:USD_JPY": 660_000}
    assert paper.open_state("research").positions == []


# {
#   "責務": {"test_live_days_and_latest_daily": "起動の後の分の有無と日の記録を確認する"},
#   "処理": ["進み具合を書いて調べる"],
#   "引数": {"paper": "仮想取引の記録"},
#   "戻り値": []
# }
def test_live_days_and_latest_daily(paper):
    assert paper.latest_daily_day() is None
    run = start(paper)
    paper.append(run, [progress_row(60_000, live=0), progress_row(120_000, live=1)])
    assert paper.has_live_progress(0, 120_000) is False
    assert paper.has_live_progress(0, 180_000) is True


# {
#   "責務": {
#     "test_backup_is_a_readable_copy_and_old_ones_are_removed": "写しと削除を確認する"
#   },
#   "処理": ["16回写して数える"],
#   "引数": {"paper": "仮想取引の記録", "tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_backup_is_a_readable_copy_and_old_ones_are_removed(paper, tmp_path):
    paper.append(start(paper), [order_row()])
    folder = tmp_path / "backups"
    folder.mkdir()
    other = folder / "keep.txt"
    other.write_text("x", encoding="ascii")
    paths = [paper.backup(folder, DAY + number) for number in range(16)]
    assert count(paths[-1], "orders") == 1
    kept = sorted(folder.glob("paper-*.sqlite"))
    assert kept == paths[-7:]
    assert other.exists()
    assert not list(folder.glob("*.part"))


# {
#   "責務": {"test_market_store_is_readonly": "読み取り専用の価格に書けないことを確認する"},
#   "処理": ["開いて書き、ないファイルも開く"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_market_store_is_readonly(tmp_path):
    path = tmp_path / "market.sqlite3"
    price = Decimal("150")
    bar = Bar("gmo_fx", "USD_JPY", 0, "bid", price, price, price, price, "quote")
    with Store(path) as store:
        store.upsert_bars([bar])
    market = open_market_readonly(path)
    try:
        assert len(market.bars("gmo_fx", "USD_JPY", "bid", 0, MINUTE_MS)) == 1
        with pytest.raises(sqlite3.OperationalError):
            market.upsert_bars([bar])
    finally:
        market.close()
    with pytest.raises(sqlite3.OperationalError):
        open_market_readonly(tmp_path / "missing.sqlite3")
    assert not (tmp_path / "missing.sqlite3").exists()


# {
#   "責務": {
#     "test_market_store_reads_while_the_recorder_writes": "記録中の書き込みが読めることを確認する"
#   },
#   "処理": ["書くたびに読む"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_market_store_reads_while_the_recorder_writes(tmp_path):
    path = tmp_path / "market.sqlite3"
    price = Decimal("150")
    with Store(path) as store:
        market = open_market_readonly(path)
        try:
            for number in range(3):
                start_ms = number * MINUTE_MS
                store.upsert_bars(
                    [Bar("gmo_fx", "USD_JPY", start_ms, "bid", *[price] * 4, "quote")]
                )
                assert len(market.bars("gmo_fx", "USD_JPY", "bid", 0, 10**12)) == number + 1
        finally:
            market.close()


# {
#   "責務": {
#     "test_config_places_the_paper_database_next_to_the_prices": "記録の場所の既定値を確認する"
#   },
#   "処理": ["項目を省いた設定を読む"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_config_places_the_paper_database_next_to_the_prices(tmp_path):
    assert load_config(DEFAULT_TOML).paper_db_path == Path("data/paper.sqlite")
    text = DEFAULT_TOML.read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if not line.startswith("paper_db_path")]
    changed = "\n".join(lines).replace("data/fx_trader.sqlite3", "else/where.sqlite3")
    path = tmp_path / "config.toml"
    path.write_text(changed, encoding="utf-8")
    # 古い設定ファイルは、価格の保存先と同じフォルダにする
    assert load_config(path).paper_db_path == Path("else/paper.sqlite")


# {
#   "責務": {
#     "test_open_state_keeps_old_day_positions": "2日より前の1日後の注文が状態に残ることを確認する"
#   },
#   "処理": ["古い予測の時刻の注文と後の進み具合を保存して読む"],
#   "引数": {"paper": "仮想取引の記録"},
#   "戻り値": []
# }
def test_open_state_keeps_old_day_positions(paper):
    pred_ms = 1_000 * 86_400_000
    order = {
        "account": "judge",
        "version": "day",
        "pred_ms": pred_ms,
        "kind": "open",
        "source": "gmo_fx",
        "symbol": "USD_JPY",
        "direction": 1,
        "type": "market",
        "horizon_min": 11440,
    }
    progress = {"minute_ms": pred_ms + 5 * 86_400_000, "live": 1, "cursors": {}}
    paper.append(paper.start_run(1, "test", {}), [Row("orders", order), Row("progress", progress)])
    assert paper.open_accounts() == ["judge"]
    assert [item["version"] for item in paper.open_state("judge").pending] == ["day"]


# {
#   "責務": {
#     "test_old_ledger_is_refused_without_being_changed":
#       "列が足りない記録を、理由を示して断り、変えないことを確認する"
#   },
#   "処理": [
#     "今の形の記録から、列と表を除いて古い形にする",
#     "開くと失敗し、場所、足りない列、直し方が分かることと、中身と表が同じことを調べる"
#   ],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_old_ledger_is_refused_without_being_changed(tmp_path):
    path = tmp_path / "paper.sqlite"
    PaperStore(path).close()
    removed = {
        "orders": ("atr", "trail_start_atr", "trail_gap_atr", "repredict"),
        "predictions": ("trade_ms", "quote_tail"),
    }
    with closing(sqlite3.connect(path)) as db, db:
        for table, names in removed.items():
            for name in names:
                db.execute(f"ALTER TABLE {table} DROP COLUMN {name}")
        db.execute("DROP TABLE exit_states")
        db.execute("DROP TABLE marks")
    before = path.read_bytes()
    with pytest.raises(SchemaError) as caught:
        PaperStore(path)
    assert path.read_bytes() == before
    # 閉じた古い記録の横に、SQLiteの補助のファイルも作らない
    assert [item.name for item in tmp_path.iterdir()] == ["paper.sqlite"]
    message = str(caught.value)
    assert str(path) in message and "移して" in message
    for table, names in removed.items():
        assert table in message
        assert all(name in message for name in names)
    with closing(sqlite3.connect(path)) as db:
        found = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert "orders" in found and not {"exit_states", "marks"} & found
