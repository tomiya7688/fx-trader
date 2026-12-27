import csv
import hashlib
import json
from pathlib import Path

from ledger_data import DAY_MS, T0, judged_set, prediction, trade, virtual_trades

from fx_trader.cli import main
from fx_trader.ledger.journal import save
from fx_trader.ledger.records import Decision
from fx_trader.ledger.report import (
    pnl_summary_text,
    render_ledger_report,
    write_ledger_report,
)
from fx_trader.storage import Store

DEFAULT = Path(__file__).resolve().parents[2] / "config" / "default.toml"
# 日本時間2026-12-03 8時
NOW = T0 + 3 * DAY_MS - 2 * 3_600_000


def filled_store(path):
    store = Store(path)
    pairs = judged_set()
    records = [item for pair in pairs for item in pair]
    records.append(Decision(pairs[0][0].key, "virtual", T0, True, "期待値が基準以上"))
    records += virtual_trades()
    records.append(
        trade(trade_id="r1", account="real", asset="crypto", symbol="BTC_JPY", pnl=1000.0)
    )
    save(store, records)
    return store


def test_report_separates_accounts_and_shows_counts(tmp_path):
    with filled_store(tmp_path / "fx.sqlite3") as store:
        path = write_ledger_report(store, tmp_path / "reports", NOW)
    assert path.name == "ledger-20261203.html"
    text = path.read_text(encoding="utf-8")
    assert "仮想口座の損益" in text and "実口座の損益" in text
    # 手計算の値: 件数、方向の正解率2/3、勝率50%、利益合計÷損失合計1.25
    assert "66.7%" in text and "1.25" in text and "50.0%" in text
    assert "予測を判定した件数" in text
    assert "国内の店頭FXには特定口座の源泉徴収がありません" in text
    assert "照合用" in text


def test_report_writes_csv_files(tmp_path):
    with filled_store(tmp_path / "fx.sqlite3") as store:
        write_ledger_report(store, tmp_path / "reports", NOW)
    folder = tmp_path / "reports"
    with (folder / "ledger-trades-20261203.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.reader(file))
    assert rows[0][:3] == ["口座", "銘柄", "取引番号"]
    assert len(rows) == 1 + 5
    accounts = {row[0] for row in rows[1:]}
    assert accounts == {"仮想", "実際"}
    with (folder / "ledger-accuracy-20261203.csv").open(encoding="utf-8-sig", newline="") as file:
        accuracy = list(csv.reader(file))
    assert accuracy[0][0] == "区分" and any(row[1] == "USD_JPY" for row in accuracy[1:])
    with (folder / "ledger-pnl-20261203.csv").open(encoding="utf-8-sig", newline="") as file:
        pnl = list(csv.reader(file))
    assert pnl[0][:3] == ["口座", "区分", "期間"]
    assert {row[1] for row in pnl[1:]} >= {"日", "月", "年"}


def test_empty_ledger_says_no_records(tmp_path):
    with Store(tmp_path / "fx.sqlite3") as store:
        text = render_ledger_report(store, NOW)
    assert "件数0" in text


def test_zero_directional_rows_show_count_zero(tmp_path):
    from fx_trader.ledger.records import judge_outcome

    with Store(tmp_path / "fx.sqlite3") as store:
        made = prediction()
        save(store, [made, judge_outcome(made, 150.0, T0 + 1)])
        text = render_ledger_report(store, NOW)
    assert "件数0" in text


def test_values_are_escaped(tmp_path):
    with Store(tmp_path / "fx.sqlite3") as store:
        made = prediction(symbol="<b>X</b>")
        from fx_trader.ledger.records import judge_outcome

        save(store, [made, judge_outcome(made, 150.5, T0 + 1)])
        text = render_ledger_report(store, NOW)
    assert "<b>X</b>" not in text and "&lt;b&gt;X&lt;/b&gt;" in text


def test_command_writes_report_and_backup(tmp_path, capsys):
    db = tmp_path / "data" / "fx.sqlite3"
    db.parent.mkdir()
    config = tmp_path / "config.toml"
    text = DEFAULT.read_text(encoding="utf-8")
    config.write_text(
        text.replace('"data/fx_trader.sqlite3"', json.dumps(db.as_posix())), encoding="utf-8"
    )
    with filled_store(db):
        pass
    assert main(["--config", str(config), "ledger-report"], now_ms=NOW) == 0
    out = capsys.readouterr().out
    assert "ledger-20261203.html" in out
    assert (tmp_path / "data" / "reports" / "ledger-20261203.html").exists()
    assert (tmp_path / "data" / "backups" / "ledger-20261203.sqlite3").exists()


def test_report_can_be_limited_to_one_account_id(tmp_path):
    with filled_store(tmp_path / "fx.sqlite3") as store:
        save(
            store,
            [
                trade(trade_id="s1", account_id="trend-01", pnl=777.0, exit_ms=T0 + 9),
                prediction(account_id="trend-01", ts_ms=T0 + 5),
            ],
        )
        everyone = render_ledger_report(store, NOW)
        only = render_ledger_report(store, NOW, account_id="trend-01")
        main = render_ledger_report(store, NOW, account_id="main")
        path = write_ledger_report(store, tmp_path / "reports", NOW, account_id="trend-01")
    assert path.name == "ledger-trend-01-20261203.html"
    # 全口座の報告は口座の識別子ごとの表を持つ
    assert "口座の識別子ごとの損益" in everyone and "trend-01" in everyone
    assert "777" in only and "口座: trend-01" in only
    # 識別子で絞ると、他の口座の取引と予測は入らない
    assert "300" not in only and "結果が分かった予測: 0件" in only
    assert "777" not in main and "口座: main" in main
    with (tmp_path / "reports" / "ledger-trades-trend-01-20261203.csv").open(
        encoding="utf-8-sig", newline=""
    ) as file:
        rows = list(csv.reader(file))
    assert rows[0][-1] == "口座の識別子" and [row[-1] for row in rows[1:]] == ["trend-01"]


def test_report_shows_the_abstain_share(tmp_path):
    with filled_store(tmp_path / "fx.sqlite3") as store:
        pairs = judged_set()
        save(store, [Decision(pairs[1][0].key, "virtual", T0, False, "見送り: 基準未達")])
        text = render_ledger_report(store, NOW)
    assert "見送りの割合" in text and "50.0%" in text and "見送り: 基準未達" in text


def test_pnl_summary_lists_each_account_with_hand_checked_values(tmp_path):
    # 仮想の取引は日ごとに 200、200、-300 の円。累計は 200、400、100 なので最大の落ち込みは 300
    with filled_store(tmp_path / "fx.sqlite3") as store:
        text = pnl_summary_text(store)
    assert "仮想口座 main" in text
    assert "取引日数: 3日" in text
    assert "損益の合計(費用を引いた後): +100円" in text
    assert "最悪の日: -300円" in text
    assert "最大の落ち込み: 300円" in text
    assert "実際口座 main" in text
    assert "損益の合計(費用を引いた後): +1,000円" in text
    assert text.index("仮想口座") < text.index("実際口座")


def test_pnl_summary_says_when_no_trades(tmp_path):
    with Store(tmp_path / "empty.sqlite3") as store:
        text = pnl_summary_text(store)
    assert text == "取引の記録がありません"


def test_pnl_report_command_prints_and_writes_nothing(tmp_path, capsys):
    db = tmp_path / "data" / "fx.sqlite3"
    db.parent.mkdir()
    config = tmp_path / "config.toml"
    text = DEFAULT.read_text(encoding="utf-8")
    config.write_text(
        text.replace('"data/fx_trader.sqlite3"', json.dumps(db.as_posix())), encoding="utf-8"
    )
    with filled_store(db):
        pass
    assert main(["--config", str(config), "pnl-report"], now_ms=NOW) == 0
    out = capsys.readouterr().out
    assert "最大の落ち込み: 300円" in out
    # 読むだけの口なので、レポートもバックアップも作らない
    assert not (tmp_path / "data" / "reports").exists()
    assert not (tmp_path / "data" / "backups").exists()


def _config_with_db(tmp_path, db):
    # テスト用の設定ファイルを作り、保存先だけ差し替える
    config = tmp_path / "config.toml"
    text = DEFAULT.read_text(encoding="utf-8")
    config.write_text(
        text.replace('"data/fx_trader.sqlite3"', json.dumps(db.as_posix())), encoding="utf-8"
    )
    return config


def test_pnl_report_without_db_creates_nothing_and_says_no_records(tmp_path, capsys):
    # 保存先が無い時は、ファイルも親フォルダも作らず、記録が無い旨を出して正常終了する
    db = tmp_path / "missing" / "fx.sqlite3"
    config = _config_with_db(tmp_path, db)
    assert main(["--config", str(config), "pnl-report"], now_ms=NOW) == 0
    out = capsys.readouterr().out
    assert "記録がありません" in out
    assert not db.exists()
    assert not db.parent.exists()


def test_pnl_report_opens_existing_db_read_only_and_keeps_bytes(tmp_path, capsys):
    # 既存の保存先は読み取り専用で開き、ファイルの中身を変えない
    db = tmp_path / "data" / "fx.sqlite3"
    db.parent.mkdir()
    with filled_store(db):
        pass
    before = hashlib.sha256(db.read_bytes()).hexdigest()
    names_before = {p.name for p in db.parent.iterdir()}
    config = _config_with_db(tmp_path, db)
    assert main(["--config", str(config), "pnl-report"], now_ms=NOW) == 0
    assert "最大の落ち込み: 300円" in capsys.readouterr().out
    # 本体ファイルの中身は変わらない
    assert hashlib.sha256(db.read_bytes()).hexdigest() == before
    # SQLiteはWAL形式を読む時に -shm と -wal を作る(読み取り専用でも作られる)。それ以外は作らない
    new_names = {p.name for p in db.parent.iterdir()} - names_before
    assert new_names <= {"fx.sqlite3-shm", "fx.sqlite3-wal"}
