import asyncio
import csv
import logging
import sqlite3
from contextlib import closing
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from paper_data import DAY_MS, T0, at, make_config, signal, walk_series
from paper_models import (
    portfolio_record,
    quote_bars,
    save_trial_at,
    save_version,
    train_bundle,
    train_record,
)

from fx_trader import cli
from fx_trader.config import load_config
from fx_trader.models import MINUTE_MS
from fx_trader.paper import runner
from fx_trader.paper.account import PaperAccount
from fx_trader.paper.runner import (
    process_minute,
    recover,
    run_paper,
    write_daily_report,
    write_symbol_report,
)
from fx_trader.paper.signals import DayPlan, SeriesCache
from fx_trader.paper.store import PaperStore, Row, open_market_readonly
from fx_trader.predict.portfolio import Options
from fx_trader.predict.sessions import trading_day
from fx_trader.storage import Store

DEFAULT_TOML = Path(__file__).resolve().parents[2] / "config" / "default.toml"
# 版の条件を緩くして、合成の価格でも建てる。損切りは狭くして、決済を増やす
CONFIG = make_config()
SYMBOLS = [("gmo_fx", "USD_JPY"), ("gmo_fx", "EUR_JPY"), ("gmo_fx", "GBP_JPY")]
USD = ("gmo_fx", "USD_JPY")
# T0は水曜の日本時間7時
DAY = int(trading_day(T0 + DAY_MS))
# 予測の履歴の後の、水曜の日本時間23時から
START = at(0, 23)
FIRST_BAR = START - 600 * MINUTE_MS
END = at(1, 8)


# {
#   "責務": {"trained": "模型を共有する"},
#   "処理": ["学習する"],
#   "引数": {},
#   "戻り値": {"value": "模型と特徴"}
# }
@pytest.fixture(scope="module")
def trained():
    bundle, features = train_bundle()
    return bundle, features


# {
#   "責務": {"cheap_costs": "合成の価格で建てる合図が出るように、版の期待値の判定を緩める"},
#   "処理": ["費用を超える判定を、期待値の向きだけにする"],
#   "引数": {"monkeypatch": "差し替え"},
#   "戻り値": []
# }
@pytest.fixture(autouse=True)
def cheap_costs(monkeypatch):
    from fx_trader.predict import registry

    # {
    #   "責務": {"decide": "見込みの向きだけで建てる向きを決める"},
    #   "処理": ["上がる見込みが半分以上なら買い"],
    #   "引数": {
    #     "decision": "建てる判定の方式",
    #     "prob_up": "上がる見込み",
    #     "size": "大きさの予測",
    #     "change": "変化の予測",
    #     "cost": "費用"
    #   },
    #   "戻り値": {"value": "向き"}
    # }
    def decide(decision, prob_up, size, change, cost):
        return np.where(prob_up >= 0.5, 1, -1).astype(np.int8)

    monkeypatch.setattr(registry, "decide", decide)


# {
#   "責務": {"Market": "価格の保存先、版、試行を持つテストの環境を表す"},
#   "フィールド": {"folder": "フォルダ", "db": "価格の保存先", "root": "模型の保存先"}
# }
class Market:
    # {
    #   "責務": {"__init__": "テストの値を用意する"},
    #   "処理": ["値を残す"],
    #   "引数": {"folder": "フォルダ", "trained": "学習済みの模型"},
    #   "戻り値": []
    # }
    def __init__(self, folder, trained):
        self.folder = folder
        self.db = folder / "fx_trader.sqlite3"
        self.root = folder / "models"
        self.paper = folder / "paper.sqlite"
        count = (END - FIRST_BAR) // MINUTE_MS
        with Store(self.db) as store:
            versions = []
            for number, (source, symbol) in enumerate(SYMBOLS[:2]):
                series = walk_series(
                    FIRST_BAR,
                    count,
                    seed=number + 3,
                    price=150.0,
                    step=0.05,
                    missing=[700 + number],
                )
                store.upsert_bars(quote_bars(source, symbol, series))
                version = save_version(self.root, trained, source, symbol)
                versions.append((version, source, symbol))
                record = train_record(version, source, symbol)
                save_trial_at(store, self.db, record, T0 - DAY_MS)
            record = portfolio_record(versions)
            record["chosen"] = [row | {"entry": "market"} for row in record["chosen"]]
            save_trial_at(store, self.db, record, T0 - DAY_MS)
        self.versions = versions

    # {
    #   "責務": {"state": "テストの条件で状態を組み立てる"},
    #   "処理": ["recoverを呼ぶ"],
    #   "引数": {
    #     "paper": "仮想取引の記録",
    #     "market": "読み取り専用の価格",
    #     "now_ms": "現在の時刻",
    #     "clock": "時計",
    #     "changes": "置き換える項目"
    #   },
    #   "戻り値": {"value": "状態"}
    # }
    def state(self, paper, market, now_ms, clock=None, **changes):
        values = {
            "config": CONFIG,
            "symbols": SYMBOLS,
            "fx_holidays": (),
            "root": self.root,
            "clock": clock or (lambda: now_ms),
        }
        return recover(paper, market, now_ms, **(values | changes))


# {
#   "責務": {"Clock": "テストで進める時計"},
#   "フィールド": {"now_ms": "現在の時刻"}
# }
class Clock:
    # {
    #   "責務": {"__init__": "テストの値を用意する"},
    #   "処理": ["値を残す"],
    #   "引数": {"now_ms": "現在の時刻"},
    #   "戻り値": []
    # }
    def __init__(self, now_ms=0):
        self.now_ms = now_ms

    # {
    #   "責務": {"__call__": "現在の時刻を返す"},
    #   "処理": ["持っている値を返す"],
    #   "引数": {},
    #   "戻り値": {"value": "時刻"}
    # }
    def __call__(self):
        return self.now_ms


# {
#   "責務": {"env": "テストの環境を作る"},
#   "処理": ["一時フォルダに作る"],
#   "引数": {"tmp_path": "一時フォルダ", "trained": "学習済みの模型"},
#   "戻り値": {"value": "環境"}
# }
@pytest.fixture
def env(tmp_path, trained):
    return Market(tmp_path, trained)


# {
#   "責務": {"run": "指定の分まで、常駐と同じ順に処理して保存する"},
#   "処理": ["状態を組み立て、1分ずつ処理して書く"],
#   "引数": {
#     "env": "テストの環境",
#     "start_ms": "開始の時刻",
#     "end_ms": "終了の時刻",
#     "clock": "時計"
#   },
#   "戻り値": {"value": "最後の状態"}
# }
def run(env, start_ms, end_ms, clock=None):
    clock = clock or Clock()
    clock.now_ms = start_ms
    market = open_market_readonly(env.db)
    try:
        with PaperStore(env.paper) as paper:
            run_id = paper.start_run(start_ms, "test", {})
            state = env.state(paper, market, start_ms, clock)
            while state.next_minute < end_ms:
                clock.now_ms = max(clock.now_ms, state.next_minute + MINUTE_MS + 10_000)
                paper.append(run_id, process_minute(state, state.next_minute))
            return state
    finally:
        market.close()


# {
#   "責務": {"query": "記録を問い合わせる"},
#   "処理": ["行を表にして返す"],
#   "引数": {"path": "ファイルの場所", "sql": "問い合わせ", "values": "問い合わせの値"},
#   "戻り値": {"value": "行の一覧"}
# }
def query(path, sql, values=()):
    with closing(sqlite3.connect(path)) as db:
        db.row_factory = sqlite3.Row
        return [dict(row) for row in db.execute(sql, values)]


# {
#   "責務": {"rows_without_run": "実行の番号を除いた行を返す"},
#   "処理": ["全部の行を読む"],
#   "引数": {"path": "ファイルの場所", "table": "表の名前"},
#   "戻り値": {"value": "行の一覧"}
# }
def rows_without_run(path, table):
    rows = query(path, f"SELECT * FROM {table}")
    for row in rows:
        row.pop("run_id")
    return rows


# {
#   "責務": {"held_minute": "判定の口座の建玉がある分を探す"},
#   "処理": ["2分を超えて持った取引を選ぶ"],
#   "引数": {"path": "ファイルの場所", "after_ms": "この時刻以後"},
#   "戻り値": {"value": "分の開始"}
# }
def held_minute(path, after_ms=0):
    rows = query(
        path,
        "SELECT entry_ms FROM trades WHERE account='judge' AND exit_ms-entry_ms>120000"
        " AND entry_ms>? ORDER BY entry_ms",
        (after_ms,),
    )
    return rows[0]["entry_ms"] + MINUTE_MS


# {
#   "責務": {
#     "test_running_produces_predictions_orders_and_trades": "予測と取引の記録を確認する"
#   },
#   "処理": ["2時間処理して調べる"],
#   "引数": {"env": "テストの環境"},
#   "戻り値": []
# }
def test_running_produces_predictions_orders_and_trades(env):
    run(env, START, START + 120 * MINUTE_MS)
    statuses = {row["status"] for row in query(env.paper, "SELECT status FROM predictions")}
    assert statuses <= {"ok", "no_entry", "no_bar"} and "ok" in statuses
    accounts = {row["account"] for row in query(env.paper, "SELECT account FROM trades")}
    assert {"judge", "research", "symbol:gmo_fx:USD_JPY"} <= accounts
    # 予測の足の後の分の始値で約定する
    fills = query(
        env.paper,
        "SELECT pred_ms, ts_ms FROM order_events WHERE status='filled' AND kind='open'",
    )
    assert fills and all(row["ts_ms"] == row["pred_ms"] + MINUTE_MS for row in fills)
    (last,) = query(env.paper, "SELECT MAX(minute_ms) AS m, COUNT(*) AS c FROM progress")
    assert last["m"] == START + 119 * MINUTE_MS


# {
#   "責務": {
#     "test_day_version_is_predicted_with_its_market": "1日後の版も市場の時刻の決まりで予測する"
#   },
#   "処理": ["1日後の版の学習の試行を足して、23時と0時の予測の分を処理する"],
#   "引数": {"env": "テストの環境", "trained": "学習済みの模型"},
#   "戻り値": []
# }
def test_day_version_is_predicted_with_its_market(env, trained):
    version = save_version(env.root, trained, *USD, horizon_min=11440, step_min=60)
    with Store(env.db) as store:
        record = train_record(version, *USD, horizon=11440)
        save_trial_at(store, env.db, record, T0 - DAY_MS)

    run(env, START, START + 62 * MINUTE_MS)

    rows = query(env.paper, "SELECT pred_ms, status FROM predictions WHERE horizon_min=11440")
    assert [row["pred_ms"] for row in rows] == [START, at(1, 0)]
    # 短い合成の足では長い足の値が作れずno_barになってよい。模型の失敗にはならない
    assert {row["status"] for row in rows} <= {"ok", "no_entry", "no_bar"}


# {
#   "責務": {
#     "test_restart_resumes_without_duplicates": "再起動しても同じ記録になることを確認する"
#   },
#   "処理": ["途中で止めて再開し、止めない場合と比べる"],
#   "引数": {
#     "env": "テストの環境",
#     "tmp_path": "一時フォルダ",
#     "trained": "学習済みの模型",
#     "offset": "再起動をずらす分"
#   },
#   "戻り値": []
# }
@pytest.mark.parametrize("offset", [0, 1, 7, 23])
def test_restart_resumes_without_duplicates(env, tmp_path, trained, offset):
    end = START + 150 * MINUTE_MS
    run(env, START, end)
    plain = {
        table: rows_without_run(env.paper, table)
        for table in ("predictions", "orders", "order_events", "trades", "progress")
    }
    stop = held_minute(env.paper, START + 20 * MINUTE_MS) + offset * MINUTE_MS
    env.paper = tmp_path / "restarted.sqlite"
    run(env, START, stop)
    # すぐに再起動する(1分も遅れない)
    run(env, stop + 5_000, end)
    for table, expected in plain.items():
        assert rows_without_run(env.paper, table) == expected, table
    assert len(query(env.paper, "SELECT * FROM runs")) == 2


# {
#   "責務": {
#     "test_restart_does_not_backfill_predictions": "止まっていた間の予測がないことを確認する"
#   },
#   "処理": ["40分止めて再開する"],
#   "引数": {"env": "テストの環境"},
#   "戻り値": []
# }
def test_restart_does_not_backfill_predictions(env):
    stop = START + 60 * MINUTE_MS
    run(env, START, stop)
    restart = stop + 40 * MINUTE_MS
    run(env, restart, restart + 20 * MINUTE_MS)
    preds = [row["pred_ms"] for row in query(env.paper, "SELECT pred_ms FROM predictions")]
    assert not [value for value in preds if stop < value < restart]
    assert [value for value in preds if value >= restart]
    minutes = query(env.paper, "SELECT minute_ms, live FROM progress ORDER BY minute_ms")
    assert [row["minute_ms"] for row in minutes] == list(
        range(START - MINUTE_MS, restart + 20 * MINUTE_MS, MINUTE_MS)
    )
    live = {row["minute_ms"]: row["live"] for row in minutes}
    assert live[stop + 5 * MINUTE_MS] == 0 and live[restart] == 1


# {
#   "責務": {
#     "test_restart_settles_positions_from_bars": "再起動で建玉が足で決済されることを確認する"
#   },
#   "処理": ["建玉がある分で止め、全決済の後に再開する"],
#   "引数": {"env": "テストの環境"},
#   "戻り値": []
# }
def test_restart_settles_positions_from_bars(env):
    # 建玉がある分で止めて、全決済の時刻の後に再起動する
    probe = START + 150 * MINUTE_MS
    run(env, START, probe)
    stop = held_minute(env.paper, START + 20 * MINUTE_MS)
    env.paper = env.folder / "stopped.sqlite"
    run(env, START, stop)
    with PaperStore(env.paper) as paper:
        held = paper.open_state("judge").positions
    assert held
    restart = at(0, 28, 0)
    state = run(env, restart, restart + 2 * MINUTE_MS)
    assert all(not account.open_keys() for account in state.accounts.values())
    trades = query(env.paper, "SELECT * FROM trades WHERE exit_ms>=?", (stop,))
    assert trades
    close_ms = at(0, 27, 30)
    assert all(row["exit_ms"] <= close_ms for row in trades)
    assert {row["reason"] for row in trades} <= {"stop", "horizon", "gap", "close_all"}
    orders = query(env.paper, "SELECT pred_ms FROM orders")
    assert all(row["pred_ms"] <= stop or row["pred_ms"] >= restart for row in orders)


# {
#   "責務": {"test_day_ends_in_yen_for_all_accounts": "全口座の日の記録と損益を確認する"},
#   "処理": ["日の締めをまたいで処理する"],
#   "引数": {"env": "テストの環境"},
#   "戻り値": []
# }
def test_day_ends_in_yen_for_all_accounts(env):
    run(env, at(1, 2, 0), at(1, 7, 10))
    day = int(trading_day(at(1, 2, 0)))
    rows = query(env.paper, "SELECT * FROM daily WHERE day=?", (day,))
    accounts = {"judge", "research", "candidate"} | {f"symbol:{s}:{n}" for s, n in SYMBOLS}
    assert {row["account"] for row in rows} == accounts
    with PaperStore(env.paper) as paper:
        # 7時より前の予測の建玉と待ちの注文は残らない
        for account in accounts:
            held = paper.open_state(account)
            assert all(row["pred_ms"] >= at(1, 7) for row in held.positions + held.pending)
        report = write_daily_report(paper, day, env.folder / "reports")
        trades = query(env.paper, "SELECT account, pnl_yen FROM trades WHERE exit_day=?", (day,))
    for row in rows:
        total = sum(
            (Decimal(t["pnl_yen"]) for t in trades if t["account"] == row["account"]), Decimal(0)
        )
        assert Decimal(row["realized_yen"]) == total
        assert row["close_all_ms"] == at(0, 27, 30)
    status = {row["account"]: row["status"] for row in rows}
    assert status["judge"] == "ok"
    assert status["candidate"] == "no_candidate"
    assert status["symbol:gmo_fx:GBP_JPY"] == "no_model"
    assert trades
    with report.open(encoding="utf-8-sig", newline="") as file:
        saved = list(csv.DictReader(file))
    assert {row["account"] for row in saved} == accounts
    assert report.name == "paper-daily-2026-03-04.csv"


# {
#   "責務": {
#     "test_closed_market_and_missing_bars_are_day_states": "足なしと休場の状態を確認する"
#   },
#   "処理": ["平日と土曜を締める"],
#   "引数": {"env": "テストの環境", "trained": "学習済みの模型"},
#   "戻り値": []
# }
def test_closed_market_and_missing_bars_are_day_states(env, trained):
    # GBP_JPYにも版を足すと、足がないのでno_price。土曜はmarket_closed
    with Store(env.db) as store:
        version = save_version(env.root, trained, "gmo_fx", "GBP_JPY")
        record = train_record(version, "gmo_fx", "GBP_JPY")
        save_trial_at(store, env.db, record, T0 - DAY_MS)
    run(env, at(1, 6, 55), at(1, 7, 2))
    saturday = at(3, 12)
    run(env, saturday, saturday + MINUTE_MS)
    market = open_market_readonly(env.db)
    try:
        with PaperStore(env.paper) as paper:
            state = env.state(paper, market, at(3, 12, 5))
            state.next_minute = at(4, 6, 59)
            state.live_from_ms = at(4, 6, 59)
            rows = process_minute(state, at(4, 6, 59))
    finally:
        market.close()
    first = {
        row["account"]: row["status"]
        for row in query(env.paper, "SELECT * FROM daily WHERE day=?", (DAY - 1,))
    }
    assert first["symbol:gmo_fx:GBP_JPY"] == "no_price"
    daily = {row.values["account"]: row.values for row in rows if row.table == "daily"}
    assert daily["symbol:gmo_fx:GBP_JPY"]["status"] == "market_closed"


# {
#   "責務": {
#     "test_fully_stopped_days_are_not_invented": "丸ごと止まった日の記録がないことを確認する"
#   },
#   "処理": ["数日止めて再開する"],
#   "引数": {"env": "テストの環境"},
#   "戻り値": []
# }
def test_fully_stopped_days_are_not_invented(env):
    run(env, at(0, 23, 0), at(0, 23, 30))
    restart = at(4, 12)
    run(env, restart, restart + MINUTE_MS)
    days = sorted({row["day"] for row in query(env.paper, "SELECT day FROM daily")})
    first = int(trading_day(at(0, 23, 0)))
    # 止まった日だけを締めて、丸ごと止まっていた日の記録は作らない
    assert days == [first]
    rows = query(env.paper, "SELECT * FROM daily WHERE account='judge'")
    assert "停止" in rows[0]["reason"]


# {
#   "責務": {"test_no_portfolio_is_recorded": "採用がない日の状態を確認する"},
#   "処理": ["試行を除いて締める"],
#   "引数": {"env": "テストの環境"},
#   "戻り値": []
# }
def test_no_portfolio_is_recorded(env):
    with closing(sqlite3.connect(env.db)) as db, db:
        db.execute("DELETE FROM trials WHERE record LIKE '%portfolio%'")
    run(env, at(1, 6, 50), at(1, 7, 2))
    rows = query(env.paper, "SELECT * FROM daily")
    status = {row["account"]: row["status"] for row in rows}
    assert status["judge"] == status["research"] == "no_portfolio"


# {
#   "責務": {"test_overrun_marks_late": "40秒を超えた残りがlateになることを確認する"},
#   "処理": ["遅い予測に差し替える"],
#   "引数": {"env": "テストの環境", "monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_overrun_marks_late(env, monkeypatch):
    clock = Clock()
    original = runner.predict_from_series

    # {
    #   "責務": {"slow": "時計を進めてから予測する"},
    #   "処理": ["41秒進める"],
    #   "引数": {"args": "元の引数", "kwargs": "元の名前付きの引数"},
    #   "戻り値": {"value": "合図"}
    # }
    def slow(*args, **kwargs):
        # 1件の予測で41秒かかる
        clock.now_ms += 41_000
        return original(*args, **kwargs)

    monkeypatch.setattr(runner, "predict_from_series", slow)
    run(env, START, START + MINUTE_MS * 6, clock)
    rows = query(env.paper, "SELECT * FROM predictions WHERE pred_ms=?", (START + 5 * MINUTE_MS,))
    assert [row["status"] for row in rows].count("late") == 1
    done = [row for row in rows if row["status"] != "late"]
    # 前の予測の時刻で遅れた版を先に処理する
    assert len(done) == 1 and done[0]["version"] == env.versions[1][0]


# {
#   "責務": {"test_delayed_minutes_are_late": "遅れて処理する分は建てないことを確認する"},
#   "処理": ["時計を30分進める"],
#   "引数": {"env": "テストの環境"},
#   "戻り値": []
# }
def test_delayed_minutes_are_late(env):
    clock = Clock()
    market = open_market_readonly(env.db)
    try:
        with PaperStore(env.paper) as paper:
            state = env.state(paper, market, START, clock)
            clock.now_ms = START + 30 * MINUTE_MS
            rows = []
            while state.next_minute < START + 5 * MINUTE_MS:
                rows += process_minute(state, state.next_minute)
    finally:
        market.close()
    statuses = [row.values["status"] for row in rows if row.table == "predictions"]
    assert statuses and set(statuses) == {"late"}
    assert not [row for row in rows if row.table == "orders"]


# {
#   "責務": {
#     "test_broken_model_does_not_stop_other_versions": "壊れた版が他を止めないことを確認する"
#   },
#   "処理": ["模型のファイルを壊す"],
#   "引数": {"env": "テストの環境"},
#   "戻り値": []
# }
def test_broken_model_does_not_stop_other_versions(env):
    broken = env.versions[0][0]
    (env.root / broken / "models.pkl").write_bytes(b"broken")
    run(env, START, START + 30 * MINUTE_MS)
    rows = query(env.paper, "SELECT version, status, reason FROM predictions")
    found = {(row["version"] == broken, row["status"]) for row in rows}
    assert (True, "model_error") in found
    assert (False, "ok") in found
    assert all(row["reason"] for row in rows if row["status"] == "model_error")


# {
#   "責務": {
#     "test_busy_market_gives_no_bar_and_continues": "価格が読めない間はno_barで続くことを確認する"
#   },
#   "処理": ["読み込みを一時失敗させる"],
#   "引数": {"env": "テストの環境", "monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_busy_market_gives_no_bar_and_continues(env, monkeypatch):
    original = runner.load_series
    clock = Clock()
    busy = (START + 10 * MINUTE_MS, START + 16 * MINUTE_MS)

    # {
    #   "責務": {"flaky": "指定の期間だけ読み込みを失敗させる"},
    #   "処理": ["時計で判定する"],
    #   "引数": {"args": "元の引数", "kwargs": "元の名前付きの引数"},
    #   "戻り値": {"value": "系列"}
    # }
    def flaky(*args, **kwargs):
        if busy[0] <= clock.now_ms < busy[1]:
            raise sqlite3.OperationalError("database is locked")
        return original(*args, **kwargs)

    monkeypatch.setattr(runner, "load_series", flaky)
    monkeypatch.setattr("fx_trader.paper.signals.load_series", flaky)
    run(env, START, START + 30 * MINUTE_MS, clock)
    rows = query(
        env.paper,
        "SELECT status FROM predictions WHERE pred_ms=?",
        (START + 15 * MINUTE_MS,),
    )
    assert {row["status"] for row in rows} == {"no_bar"}
    later = query(
        env.paper, "SELECT status FROM predictions WHERE pred_ms=?", (START + 20 * MINUTE_MS,)
    )
    assert "ok" in {row["status"] for row in later}
    (progress,) = query(env.paper, "SELECT COUNT(*) AS c FROM progress")
    assert progress["c"] == 31


# {
#   "責務": {"drive": "時計を進めながら、常駐の本体を指定の時刻まで動かす"},
#   "処理": [
#     "待ちの代わりに時計を進め、指定の時刻を過ぎたら停止を指示する"
#   ],
#   "引数": {"env": "環境", "monkeypatch": "差し替え", "start_ms": "開始", "end_ms": "停止"},
#   "戻り値": {"waits": "待った秒数の一覧"}
# }
def drive(env, monkeypatch, start_ms, end_ms):
    clock = Clock(start_ms)
    waits = []

    # {
    #   "責務": {"wait": "待たずに時計を進める"},
    #   "処理": ["秒を足し、終了の時刻で停止する"],
    #   "引数": {"stop": "停止か再起動の指定", "seconds": "待つ秒数"},
    #   "戻り値": {"value": "停止ならTrue"}
    # }
    async def wait(stop, seconds):
        waits.append(seconds)
        clock.now_ms += int(seconds * 1000) + 1
        if clock.now_ms >= end_ms:
            stop.set()
        await asyncio.sleep(0)
        return stop.is_set()

    monkeypatch.setattr(runner, "_wait", wait)
    config = replace(load_config(DEFAULT_TOML), db_path=env.db, paper_db_path=env.paper)
    config = replace(config, gmo_fx_symbols=tuple(name for _, name in SYMBOLS))
    config = replace(config, gmo_crypto_symbols=(), bitflyer_products=(), fx_holidays=())
    context = cli.Context(config, None, start_ms)
    asyncio.run(run_paper(context, CONFIG, asyncio.Event(), clock))
    return waits


# {
#   "責務": {
#     "test_run_paper_records_and_reports_the_day": "本体が記録、レポート、写しを作ることを確認する"
#   },
#   "処理": ["日の締めをまたいで動かし、消して再起動する"],
#   "引数": {"env": "テストの環境", "monkeypatch": "差し替え", "caplog": "ログの記録"},
#   "戻り値": []
# }
def test_run_paper_records_and_reports_the_day(env, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="fx_trader.paper")
    drive(env, monkeypatch, at(1, 6, 45), at(1, 7, 5))
    (run_row,) = query(env.paper, "SELECT * FROM runs")
    assert run_row["code_version"]
    assert query(env.paper, "SELECT * FROM daily")
    reports = list((env.folder / "reports" / "paper").glob("*.csv"))
    backups = list((env.folder / "backups" / "paper").glob("*.sqlite"))
    assert sorted(path.name for path in reports) == [
        "paper-daily-2026-03-04.csv",
        "paper-symbols-2026-03-04.csv",
    ]
    assert [path.name for path in backups] == ["paper-2026-03-04.sqlite"]
    assert "仮想取引を開始します" in caplog.text
    assert "メモリ" in caplog.text
    # レポートと写しがなければ、起動の時に作り直す
    daily = env.folder / "reports" / "paper" / "paper-daily-2026-03-04.csv"
    daily.unlink()
    backups[0].unlink()
    drive(env, monkeypatch, at(1, 7, 10), at(1, 7, 12))
    assert daily.exists() and backups[0].exists()


# {
#   "責務": {"test_ledger_failure_stops_entries": "書き込みの失敗の間は建てないことを確認する"},
#   "処理": ["追記を一時失敗させる"],
#   "引数": {"env": "テストの環境", "monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_ledger_failure_stops_entries(env, monkeypatch):
    failing = (START + 10 * MINUTE_MS, START + 25 * MINUTE_MS)
    original = PaperStore.append
    clock_at = []

    # {
    #   "責務": {"append": "指定の期間だけ追記を失敗させる"},
    #   "処理": ["時計で判定する"],
    #   "引数": {"run_id": "実行の番号", "rows": "行"},
    #   "戻り値": []
    # }
    def append(self, run_id, rows):
        now = clock_at[-1]()
        if failing[0] <= now < failing[1]:
            raise sqlite3.OperationalError("disk I/O error")
        original(self, run_id, rows)

    original_run = runner.run_paper

    # {
    #   "責務": {"run_with_clock": "時計を残してから本体を動かす"},
    #   "処理": ["時計を一覧に足す"],
    #   "引数": {
    #     "context": "実行の情報",
    #     "config": "設定",
    #     "stop": "停止か再起動の指定",
    #     "clock": "時計"
    #   },
    #   "戻り値": []
    # }
    async def run_with_clock(context, config, stop, clock):
        clock_at.append(clock)
        await original_run(context, config, stop, clock)

    monkeypatch.setattr(PaperStore, "append", append)
    monkeypatch.setattr(f"{__name__}.run_paper", run_with_clock)
    waits = drive(env, monkeypatch, START, START + 45 * MINUTE_MS)
    # 書けない間は、待ちを倍にしながら書き直す
    assert [1, 2, 4, 8, 16, 32, 60, 60] == waits[waits.index(1) :][:8]
    orders = query(env.paper, "SELECT pred_ms FROM orders WHERE kind='open'")
    assert not [row for row in orders if failing[0] < row["pred_ms"] < failing[1] - 60_000]
    assert [row for row in orders if row["pred_ms"] >= failing[1]]
    minutes = [row["minute_ms"] for row in query(env.paper, "SELECT minute_ms FROM progress")]
    assert minutes == list(range(minutes[0], minutes[-1] + 1, MINUTE_MS))


# {
#   "責務": {"test_runner_never_writes_market_db": "価格の保存先が変わらないことを確認する"},
#   "処理": ["動かす前後で比べる"],
#   "引数": {"env": "テストの環境", "monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_runner_never_writes_market_db(env, monkeypatch):
    before = (env.db.stat().st_mtime_ns, env.db.read_bytes())
    drive(env, monkeypatch, at(1, 6, 45), at(1, 7, 5))
    assert (env.db.stat().st_mtime_ns, env.db.read_bytes()) == before
    wal = env.db.with_name(env.db.name + "-wal")
    assert not wal.exists() or wal.stat().st_size == 0


# {
#   "責務": {"test_memory_budget": "価格の保持が上限を超えないことを確認する"},
#   "処理": ["200銘柄を読む"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_memory_budget(tmp_path):
    names = [f"SYM{number:03d}" for number in range(200)]
    with Store(tmp_path / "many.sqlite3") as store:
        series = walk_series(T0, 60, seed=1)
        for name in names:
            store.upsert_bars(quote_bars("gmo_crypto", name, series))
        # 60本の足が100銘柄分より少し多く入る上限
        cache = SeriesCache(store, 300_000)
        for name in names:
            found = cache.update("gmo_crypto", name, T0 + 60 * MINUTE_MS)
            assert len(found.ts_ms) == 60
            assert cache.size_bytes <= 300_000
    assert cache.size_bytes > 0
    # 本番の上限は、200銘柄の40日分を超える
    assert 200 * 41 * 1440 * 48 <= runner.SERIES_CACHE_BYTES
    assert runner.SERIES_CACHE_BYTES <= 1_000_000_000
    assert load_config(DEFAULT_TOML).paper_model_cache_mb == 2000
    assert runner.MODEL_CACHE_BYTES == 2_000_000_000


# {
#   "責務": {"test_process_memory_is_measured": "メモリの使用量が測れることを確認する"},
#   "処理": ["値を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_process_memory_is_measured():
    assert runner.process_memory_bytes() > 10_000_000


# {
#   "責務": {
#     "test_paper_command_uses_lock_log_and_pid": "paperコマンドのロック、ログ、処理番号を確認する"
#   },
#   "処理": ["本体を差し替えて実行する"],
#   "引数": {"tmp_path": "一時フォルダ", "monkeypatch": "差し替え", "env": "テストの環境"},
#   "戻り値": []
# }
def test_paper_command_uses_lock_log_and_pid(tmp_path, monkeypatch, env):
    config = DEFAULT_TOML.read_text(encoding="utf-8")
    config = config.replace("data/fx_trader.sqlite3", env.db.as_posix())
    config = config.replace("data/paper.sqlite", env.paper.as_posix())
    path = tmp_path / "config.toml"
    path.write_text(config, encoding="utf-8")
    seen = []

    # {
    #   "責務": {"fake": "本体の代わりに引数を残す"},
    #   "処理": ["設定を一覧に足す"],
    #   "引数": {
    #     "context": "実行の情報",
    #     "predict_config": "予測の設定",
    #     "stop": "停止か再起動の指定",
    #     "clock": "時計"
    #   },
    #   "戻り値": []
    # }
    async def fake(context, predict_config, stop, clock=None):
        seen.append((context.config.paper_db_path, predict_config.horizons))

    monkeypatch.setattr(runner, "run_paper", fake)
    monkeypatch.setattr(runner, "limit_resources", lambda: seen.append("limited"))
    monkeypatch.setattr(cli, "_setup_log", lambda log: seen.append(log.name))
    predict = DEFAULT_TOML.parent / "predict.toml"
    code = cli.main(["--config", str(path), "--predict-config", str(predict), "paper"])
    assert code == 0
    assert seen == ["paper.log", "limited", (env.paper, (15, 60, 240, 1440, 11440))]
    assert (env.folder / "paper.pid").read_text(encoding="ascii").isdigit()
    assert (env.folder / "paper.lock").exists()
    missing = ["--config", str(path), "--predict-config", str(tmp_path / "none.toml"), "paper"]
    assert cli.main(missing) == 1


# {
#   "責務": {"timed_orders": "判断した建ての注文と、約定の時刻を読む"},
#   "処理": ["注文と約定の状態の行を結ぶ"],
#   "引数": {"path": "仮想取引の記録"},
#   "戻り値": {"rows": "(予測の時刻, 判断の時刻, 約定の時刻)の一覧"}
# }
def timed_orders(path):
    return query(
        path,
        "SELECT o.pred_ms, o.decided_ms, e.ts_ms FROM orders o JOIN order_events e"
        " ON e.account=o.account AND e.version=o.version AND e.pred_ms=o.pred_ms"
        " AND e.kind=o.kind WHERE o.kind='open' AND e.status='filled'",
    )


# {
#   "責務": {
#     "test_slow_prediction_never_fills_a_known_price":
#       "約定の足の価格が分かる時刻まで掛かった予測は、建てないことを確認する"
#   },
#   "処理": [
#     "分の処理が遅れて始まるか、予測に長く掛かるようにして動かし、",
#     "約定した注文の判断が全部期限より前か調べる"
#   ],
#   "引数": {
#     "env": "テストの環境", "monkeypatch": "差し替え",
#     "delay_s": "分の終わりから処理を始めるまでの秒", "cost_s": "1件の予測に掛かる秒"
#   },
#   "戻り値": []
# }
@pytest.mark.parametrize(("delay_s", "cost_s"), [(100, 0), (59, 0), (10, 49)])
def test_slow_prediction_never_fills_a_known_price(env, monkeypatch, delay_s, cost_s):
    clock = Clock()
    original = runner.predict_from_series

    # {
    #   "責務": {"slow": "時計を進めてから予測する"},
    #   "処理": ["指定の秒だけ進める"],
    #   "引数": {"args": "元の引数", "kwargs": "元の名前付きの引数"},
    #   "戻り値": {"value": "合図"}
    # }
    def slow(*args, **kwargs):
        clock.now_ms += cost_s * 1000
        return original(*args, **kwargs)

    monkeypatch.setattr(runner, "predict_from_series", slow)
    market = open_market_readonly(env.db)
    try:
        with PaperStore(env.paper) as paper:
            run_id = paper.start_run(START, "test", {})
            state = env.state(paper, market, START, clock)
            while state.next_minute < START + 40 * MINUTE_MS:
                clock.now_ms = state.next_minute + MINUTE_MS + delay_s * 1000
                paper.append(run_id, process_minute(state, state.next_minute))
    finally:
        market.close()
    statuses = {row["status"] for row in query(env.paper, "SELECT status FROM predictions")}
    assert statuses == {"late"}
    assert not query(env.paper, "SELECT * FROM orders")
    assert not query(env.paper, "SELECT * FROM trades")


# {
#   "責務": {
#     "test_filled_orders_were_decided_before_the_fill_bar":
#       "約定した注文が、約定の足より前の判断の時刻を持つことを確認する"
#   },
#   "処理": ["普通に動かして、約定した建ての注文の時刻を比べる"],
#   "引数": {"env": "テストの環境"},
#   "戻り値": []
# }
def test_filled_orders_were_decided_before_the_fill_bar(env):
    run(env, START, START + 60 * MINUTE_MS)
    found = timed_orders(env.paper)
    assert found
    for row in found:
        assert row["pred_ms"] <= row["decided_ms"] < row["ts_ms"] - 2_000


# {
#   "責務": {
#     "test_slow_account_decision_is_recorded_as_late":
#       "予測が間に合っても、口座の判断が期限を過ぎれば建てないことを確認する"
#   },
#   "処理": ["円の値の読み込みで時計を60秒進める"],
#   "引数": {"env": "テストの環境", "monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_slow_account_decision_is_recorded_as_late(env, monkeypatch):
    clock = Clock()
    original = runner.LiveRates.at

    # {
    #   "責務": {"slow": "時計を進めてから円の値を返す"},
    #   "処理": ["60秒進める"],
    #   "引数": {"args": "元の引数"},
    #   "戻り値": {"value": "円の値"}
    # }
    def slow(*args, **kwargs):
        clock.now_ms += 60_000
        return original(*args, **kwargs)

    monkeypatch.setattr(runner.LiveRates, "at", slow)
    run(env, START, START + 20 * MINUTE_MS, clock)
    rejected = query(env.paper, "SELECT reason FROM order_events WHERE status='rejected'")
    assert "late" in {row["reason"] for row in rejected}
    assert not timed_orders(env.paper)


# {
#   "責務": {
#     "test_late_versions_go_first_next_time":
#       "遅れた版を次の予測の時刻で先に処理し、同じ版ばかり遅れないことを確認する"
#   },
#   "処理": ["1件の予測に41秒掛けて、2回の予測の時刻で処理できた版を調べる"],
#   "引数": {"env": "テストの環境", "monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_late_versions_go_first_next_time(env, monkeypatch):
    clock = Clock()
    original = runner.predict_from_series

    # {
    #   "責務": {"slow": "時計を進めてから予測する"},
    #   "処理": ["41秒進める"],
    #   "引数": {"args": "元の引数", "kwargs": "元の名前付きの引数"},
    #   "戻り値": {"value": "合図"}
    # }
    def slow(*args, **kwargs):
        clock.now_ms += 41_000
        return original(*args, **kwargs)

    monkeypatch.setattr(runner, "predict_from_series", slow)
    run(env, START, START + 16 * MINUTE_MS, clock)
    rows = query(env.paper, "SELECT version FROM predictions WHERE status!='late' ORDER BY pred_ms")
    first, second = (version for version, _, _ in env.versions)
    assert [row["version"] for row in rows] == [first, second, first, second]


# {
#   "責務": {
#     "test_idle_time_preloads_the_days_models": "空き時間に当日の版を先に読むことを確認する"
#   },
#   "処理": ["常駐の状態で、空き時間の処理を終わるまで呼ぶ"],
#   "引数": {"env": "テストの環境"},
#   "戻り値": []
# }
def test_idle_time_preloads_the_days_models(env):
    market = open_market_readonly(env.db)
    try:
        with PaperStore(env.paper) as paper:
            state = env.state(paper, market, START)
            steps = 0
            while runner.prepare_step(state):
                steps += 1
                assert steps < 10
    finally:
        market.close()
    assert steps == 2
    assert all(version in state.models for version, _, _ in env.versions)


# {
#   "責務": {
#     "test_cache_is_rebuilt_after_each_reconcile":
#       "照合の後と、照合がないまま26時間が過ぎた時に、価格の保持を作り直すことを確認する"
#   },
#   "処理": ["照合の印を書き換えて、作り直しの回数を数える"],
#   "引数": {"env": "テストの環境", "monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_cache_is_rebuilt_after_each_reconcile(env, monkeypatch):
    rebuilt = []
    original = SeriesCache.invalidate
    clock = Clock(START)

    # {
    #   "責務": {"counting": "作り直しを数える"},
    #   "処理": ["時刻を残して呼ぶ"],
    #   "引数": {"cache": "保持"},
    #   "戻り値": []
    # }
    def counting(cache):
        rebuilt.append(clock.now_ms)
        original(cache)

    monkeypatch.setattr(SeriesCache, "invalidate", counting)
    marker = env.folder / "reconcile.done"
    marker.write_text(str(START - DAY_MS), encoding="ascii")
    market = open_market_readonly(env.db)
    try:
        with PaperStore(env.paper) as paper:
            state = env.state(paper, market, START, clock)
            process_minute(state, state.next_minute)
            assert rebuilt == []
            marker.write_text(str(START + 5), encoding="ascii")
            for offset in (1, 2):
                clock.now_ms = START + offset * MINUTE_MS + 10_000
                process_minute(state, state.next_minute)
            assert rebuilt == [START + MINUTE_MS + 10_000]
            # 読めない印は無視する
            marker.write_text("", encoding="ascii")
            runner.prepare_step(state)
            assert len(rebuilt) == 1
            clock.now_ms = rebuilt[0] + 26 * 3_600_000
            runner.prepare_step(state)
            assert len(rebuilt) == 2
    finally:
        market.close()


# {
#   "責務": {
#     "test_daily_summary_shows_the_no_bar_rate_per_symbol":
#       "日の締めの後に、銘柄ごとの足がない予測の割合を残して表示することを確認する"
#   },
#   "処理": ["1つの銘柄の足を止めて日の締めをまたぎ、CSVとログを調べる"],
#   "引数": {"env": "テストの環境", "monkeypatch": "差し替え", "caplog": "ログの記録"},
#   "戻り値": []
# }
def test_daily_summary_shows_the_no_bar_rate_per_symbol(env, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="fx_trader.paper")
    with closing(sqlite3.connect(env.db)) as db, db:
        db.execute("DELETE FROM bars WHERE symbol='EUR_JPY' AND start_ms>=?", (at(1, 3, 5),))
    drive(env, monkeypatch, at(1, 3), at(1, 7, 5))
    path = env.folder / "reports" / "paper" / "paper-symbols-2026-03-04.csv"
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = {row["symbol"]: row for row in csv.DictReader(file)}
    counted = query(
        env.paper,
        "SELECT symbol, COUNT(*) AS n, SUM(status='no_bar') AS missing FROM predictions"
        " WHERE pred_ms<? GROUP BY symbol",
        (at(1, 7),),
    )
    assert counted
    for row in counted:
        found = rows[row["symbol"]]
        assert int(found["predictions"]) == row["n"]
        assert int(found["no_bar"]) == row["missing"]
        assert float(found["no_bar_rate"]) == pytest.approx(row["missing"] / row["n"], abs=1e-4)
    assert int(rows["EUR_JPY"]["no_bar"]) > 0 == int(rows["USD_JPY"]["no_bar"])
    assert "足がない予測の割合" in caplog.text and "EUR_JPY" in caplog.text
    # レポートがなければ、起動の時に作り直す
    path.unlink()
    drive(env, monkeypatch, at(1, 7, 10), at(1, 7, 12))
    assert path.exists()


# {
#   "責務": {
#     "test_quote_tail_is_stored_and_kept_out_of_the_judge_account":
#       "約定の足の後の予測に印が付き、判定の口座だけが建てないことを確認する"
#   },
#   "処理": [
#     "約定の足が途中で終わる銘柄を組み合わせに足して処理する",
#     "予測と、口座ごとの注文の印を調べる"
#   ],
#   "引数": {"env": "テストの環境", "trained": "学習済みの模型"},
#   "戻り値": []
# }
def test_quote_tail_is_stored_and_kept_out_of_the_judge_account(env, trained):
    key = ("bitflyer", "BTC_JPY")
    trade_end = START + 30 * MINUTE_MS
    series = walk_series(FIRST_BAR, (END - FIRST_BAR) // MINUTE_MS, seed=9, price=150.0)
    quotes = quote_bars(*key, series)
    # 約定の足は、境目より前の分だけを保存する
    trades = [
        replace(bar, price_type="trade", origin="execution")
        for bar in quotes
        if bar.price_type == "bid" and bar.start_ms < trade_end
    ]
    tables = {key[1]: {str(hour): 0.01 for hour in range(24)}}
    inputs = {"source": key[0], "symbol": key[1], "others": {}, "spread_tables": tables}
    version = save_version(env.root, trained, *key, input=inputs)
    with Store(env.db) as store:
        store.upsert_bars(quotes + trades)
        save_trial_at(store, env.db, train_record(version, *key), T0 - DAY_MS)
        record = portfolio_record([*env.versions, (version, *key)])
        record["chosen"] = [row | {"entry": "market"} for row in record["chosen"]]
        save_trial_at(store, env.db, record, T0 - DAY_MS)
    market = open_market_readonly(env.db)
    clock = Clock(START)
    try:
        with PaperStore(env.paper) as paper:
            run_id = paper.start_run(START, "test", {})
            state = env.state(paper, market, START, clock, symbols=[*SYMBOLS, key])
            while state.next_minute < START + 120 * MINUTE_MS:
                clock.now_ms = state.next_minute + MINUTE_MS + 10_000
                paper.append(run_id, process_minute(state, state.next_minute))
    finally:
        market.close()
    rows = query(env.paper, "SELECT * FROM predictions WHERE status IN ('ok', 'no_entry')")
    own = [row for row in rows if row["source"] == key[0]]
    before = [row for row in own if row["pred_ms"] <= trade_end]
    after = [row for row in own if row["pred_ms"] > trade_end]
    assert before and after
    assert all(
        (row["trade_ms"], row["quote_tail"]) == (row["pred_ms"] - MINUTE_MS, 0) for row in before
    )
    assert {(row["trade_ms"], row["quote_tail"]) for row in after} == {(trade_end - MINUTE_MS, 1)}
    fx = {(row["trade_ms"], row["quote_tail"]) for row in rows if row["source"] == "gmo_fx"}
    assert fx == {(None, 0)}
    orders = query(
        env.paper,
        "SELECT o.account, o.quantity, o.quote_tail, e.reason FROM orders o"
        " JOIN order_events e ON e.account=o.account AND e.version=o.version"
        " AND e.pred_ms=o.pred_ms AND e.kind=o.kind AND e.status IN ('pending', 'rejected')"
        " WHERE o.kind='open' AND o.source=? AND o.pred_ms>?",
        (key[0], trade_end),
    )
    assert {row["quote_tail"] for row in orders} == {1}
    judged = [row for row in orders if row["account"] == "judge"]
    assert judged
    assert {(row["quantity"], row["reason"]) for row in judged} == {(None, "quote_tail")}
    for name in ("research", "symbol:bitflyer:BTC_JPY"):
        assert [row for row in orders if row["account"] == name and row["quantity"]]
    assert "quote_tail" not in {row["reason"] for row in orders if row["account"] != "judge"}


# {
#   "責務": {
#     "test_daily_reports_show_both_input_groups":
#       "日のレポートが、気配の足を含む入力と含まない入力を分けて示すことを確認する"
#   },
#   "処理": ["2つの組の予測、注文、取引を保存して、CSVを調べる"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_daily_reports_show_both_input_groups(tmp_path):
    pred_ms = at(1, 10)
    symbol = {"source": "bitflyer", "symbol": "BTC_JPY"}
    day_values = {
        "account": "research",
        "day": DAY,
        "status": "ok",
        "start_balance_yen": Decimal("100000"),
        "realized_yen": Decimal("6.50"),
        "trades": 3,
        "close_all_ms": at(2, 3, 30),
    }
    rows = [Row("daily", day_values)]
    for number, (tail, pnl) in enumerate([(1, "10.25"), (1, "-1.75"), (0, "-2.00")]):
        shared = symbol | {"version": f"v{number}", "pred_ms": pred_ms}
        prediction = {"horizon_min": 15, "status": "ok", "quote_tail": tail}
        order = {"account": "research", "kind": "open", "direction": 1, "type": "market"}
        trade = {
            "account": "research",
            "direction": 1,
            "quantity": Decimal("1"),
            "entry_ms": pred_ms + MINUTE_MS,
            "exit_ms": pred_ms + 2 * MINUTE_MS,
            "entry_price": Decimal("1"),
            "exit_price": Decimal("1"),
            "fee_yen": Decimal("0"),
            "pnl_yen": Decimal(pnl),
            "reason": "horizon",
            "exit_day": DAY,
        }
        rows.append(Row("predictions", shared | prediction))
        rows.append(Row("orders", shared | order | {"quote_tail": tail}))
        rows.append(Row("trades", shared | trade))
    late = symbol | {"version": "late", "pred_ms": pred_ms, "horizon_min": 15, "status": "late"}
    rows.append(Row("predictions", late))
    with PaperStore(tmp_path / "paper.sqlite") as paper:
        paper.append(paper.start_run(1, "test", {}), rows)
        daily = write_daily_report(paper, DAY, tmp_path)
        symbols = write_symbol_report(paper, DAY, tmp_path)
    with daily.open(encoding="utf-8-sig", newline="") as file:
        (found,) = list(csv.DictReader(file))
    assert (found["trades"], found["realized_yen"]) == ("3", "6.50")
    assert (found["quote_tail_trades"], found["quote_tail_realized_yen"]) == ("2", "8.50")
    assert (found["no_quote_tail_trades"], found["no_quote_tail_realized_yen"]) == ("1", "-2.00")
    with symbols.open(encoding="utf-8-sig", newline="") as file:
        (found,) = list(csv.DictReader(file))
    assert (found["predictions"], found["quote_tail"], found["no_quote_tail"]) == ("4", "2", "1")


# {
#   "責務": {"choose": "組み合わせの条件を指定の値にした試行を足す"},
#   "処理": ["版ごとの条件を置き換えた、後の番号の採用の試行を保存する"],
#   "引数": {
#     "env": "テストの環境", "changes": "版ごとの置き換える条件", "versions": "版の一覧",
#     "extra": "試行の項目"
#   },
#   "戻り値": []
# }
def choose(env, changes, versions=None, **extra):
    record = portfolio_record(versions or env.versions) | extra
    base = {"entry": "market", "take_profit_atr": 0.0}
    record["chosen"] = [row | base | changes for row in record["chosen"]]
    with Store(env.db) as store:
        save_trial_at(store, env.db, record, T0 - DAY_MS)


# {
#   "責務": {
#     "test_restart_keeps_the_exit_method": "決済の方式の状態が再起動で保たれることを確認する"
#   },
#   "処理": ["方式で決済する建玉を持つ間に再起動して、止めない場合の記録と比べる"],
#   "引数": {"env": "テストの環境", "tmp_path": "一時フォルダ", "changes": "置き換える条件"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    "changes",
    [
        {"exit_rule": "trail", "trail_start_atr": 0.0, "trail_gap_atr": 0.5},
        {"exit_rule": "repredict"},
    ],
    ids=["trail", "repredict"],
)
def test_restart_keeps_the_exit_method(env, tmp_path, changes):
    choose(env, changes)
    end = START + 150 * MINUTE_MS
    run(env, START, end)
    tables = ("predictions", "orders", "order_events", "trades", "exit_states", "progress")
    plain = {name: rows_without_run(env.paper, name) for name in tables}
    reasons = {row["reason"] for row in plain["trades"] if row["account"] == "judge"}
    rule = changes["exit_rule"]
    assert rule in reasons
    # 判定の口座で、この方式で決済した建玉を持っている間に再起動する
    (found,) = query(
        env.paper,
        "SELECT entry_ms, exit_ms FROM trades WHERE account='judge' AND reason=?"
        " ORDER BY entry_ms LIMIT 1",
        (rule,),
    )
    for number, stop in enumerate((found["exit_ms"], found["exit_ms"] + MINUTE_MS)):
        env.paper = tmp_path / f"restarted{number}.sqlite"
        run(env, START, stop)
        run(env, stop + 5_000, end)
        for name, expected in plain.items():
            assert rows_without_run(env.paper, name) == expected, name


# {
#   "責務": {
#     "test_held_reprediction_versions_are_still_predicted":
#       "版の一覧から外れた建玉の版の予測が続くことを確認する"
#   },
#   "処理": ["建玉がある状態で版の一覧を空にして、予測の行を調べる"],
#   "引数": {"env": "テストの環境"},
#   "戻り値": []
# }
def test_held_reprediction_versions_are_still_predicted(env):
    choose(env, {"exit_rule": "repredict"})
    market = open_market_readonly(env.db)
    clock = Clock(START)
    try:
        with PaperStore(env.paper) as paper:
            run_id = paper.start_run(START, "test", {})
            state = env.state(paper, market, START, clock)
            while not state.accounts["judge"].watched():
                clock.now_ms = state.next_minute + MINUTE_MS + 10_000
                paper.append(run_id, process_minute(state, state.next_minute))
            held = {item[0] for item in state.accounts["judge"].watched()}
            day = int(trading_day(state.next_minute))
            state.plans = {day: DayPlan(day, {"judge": ()}, {}, {})}
            while state.next_minute % (5 * MINUTE_MS) != 4 * MINUTE_MS:
                clock.now_ms = state.next_minute + MINUTE_MS + 10_000
                process_minute(state, state.next_minute)
            clock.now_ms = state.next_minute + MINUTE_MS + 10_000
            watched = {item[0] for item in state.accounts["judge"].watched()}
            rows = process_minute(state, state.next_minute)
    finally:
        market.close()
    found = {row.values["version"] for row in rows if row.table == "predictions"}
    assert held and watched and watched <= found


# {
#   "責務": {
#     "test_unsupported_portfolio_is_refused_and_recorded":
#       "対応していない組み合わせを使わず、理由を残すことを確認する"
#   },
#   "処理": ["日の締めをまたいで処理して、日の記録、注文、ログを調べる"],
#   "引数": {
#     "env": "テストの環境",
#     "caplog": "ログの記録",
#     "changes": "置き換える条件",
#     "extra": "試行に足す項目",
#     "word": "理由に含まれる語"
#   },
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("changes", "extra", "word"),
    [
        ({"exit_rule": "peak"}, {}, "peak"),
        ({"scale_in": 2}, {}, "scale_in"),
        ({}, {"config": {"position_mode": "version"}}, "version"),
    ],
)
def test_unsupported_portfolio_is_refused_and_recorded(env, caplog, changes, extra, word):
    choose(env, changes, **extra)
    run(env, at(1, 6, 40), at(1, 7, 2))
    rows = {row["account"]: row for row in query(env.paper, "SELECT * FROM daily")}
    for account in ("judge", "research"):
        assert rows[account]["status"] == "unsupported_portfolio"
        assert word in rows[account]["reason"]
    orders = query(env.paper, "SELECT DISTINCT account FROM orders")
    assert orders and not {"judge", "research"} & {row["account"] for row in orders}
    assert "対応していない" in caplog.text and word in caplog.text


# {
#   "責務": {
#     "test_lagging_cross_trade_bars_keep_the_judge_account_out":
#       "他の銘柄の約定の足だけが遅れた入力にも印が付き、判定の口座が建てないことを確認する"
#   },
#   "処理": [
#     "入力の銘柄の約定の足は全部、他の銘柄の約定の足は途中までにする",
#     "他の銘柄も使う版だけの組み合わせで処理して、予測と注文を調べる"
#   ],
#   "引数": {"env": "テストの環境"},
#   "戻り値": []
# }
def test_lagging_cross_trade_bars_keep_the_judge_account_out(env):
    main, cross = ("bitflyer", "BTC_JPY"), ("bitflyer", "ETH_JPY")
    cross_end = START + 30 * MINUTE_MS
    count = (END - FIRST_BAR) // MINUTE_MS
    trained = train_bundle(cross="ETH_JPY")
    bars = []
    for key, seed, trade_end in ((main, 9, END), (cross, 10, cross_end)):
        quotes = quote_bars(*key, walk_series(FIRST_BAR, count, seed=seed, price=150.0))
        bars += quotes + [
            replace(bar, price_type="trade", origin="execution")
            for bar in quotes
            if bar.price_type == "bid" and bar.start_ms < trade_end
        ]
    tables = {key[1]: {str(hour): 0.01 for hour in range(24)} for key in (main, cross)}
    inputs = {
        "source": main[0],
        "symbol": main[1],
        "others": {"ETH_JPY": "ETH_JPY"},
        "spread_tables": tables,
    }
    version = save_version(env.root, trained, *main, input=inputs, others=["ETH_JPY"])
    with Store(env.db) as store:
        store.upsert_bars(bars)
        save_trial_at(store, env.db, train_record(version, *main), T0 - DAY_MS)
    choose(env, {}, [(version, *main)])
    market = open_market_readonly(env.db)
    clock = Clock(START)
    try:
        with PaperStore(env.paper) as paper:
            run_id = paper.start_run(START, "test", {})
            state = env.state(paper, market, START, clock, symbols=[*SYMBOLS, main])
            while state.next_minute < START + 90 * MINUTE_MS:
                clock.now_ms = state.next_minute + MINUTE_MS + 10_000
                paper.append(run_id, process_minute(state, state.next_minute))
    finally:
        market.close()
    rows = query(env.paper, "SELECT * FROM predictions WHERE status IN ('ok', 'no_entry')")
    after = [row for row in rows if row["version"] == version and row["pred_ms"] > cross_end]
    assert after
    assert {(row["trade_ms"], row["quote_tail"]) for row in after} == {(cross_end - MINUTE_MS, 1)}
    judged = query(
        env.paper,
        "SELECT o.quantity, e.reason FROM orders o JOIN order_events e ON e.account=o.account"
        " AND e.version=o.version AND e.pred_ms=o.pred_ms AND e.kind=o.kind"
        " WHERE o.account='judge' AND o.pred_ms>? AND o.kind='open'",
        (cross_end,),
    )
    assert judged
    assert {(row["quantity"], row["reason"]) for row in judged} == {(None, "quote_tail")}


# {
#   "責務": {
#     "test_daily_report_splits_marks_and_carry":
#       "日のレポートが確定、評価、費用、日の損益を分けることを確認する"
#   },
#   "処理": ["2日分の行を保存してCSVを調べる"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_daily_report_splits_marks_and_carry(tmp_path):
    shared = {"account": "judge", "version": "day", "pred_ms": at(0, 9)}
    daily = {
        "account": "judge",
        "status": "ok",
        "start_balance_yen": Decimal("100000"),
        "close_all_ms": at(0, 27, 30),
    }
    first = [
        Row("daily", daily | {"day": DAY - 1, "realized_yen": Decimal("0"), "trades": 0}),
        Row("marks", shared | mark_values("mark", DAY - 1, "-30")),
        Row("marks", shared | mark_values("carry", DAY - 1, "-5")),
    ]
    trade = {
        "source": "gmo_fx",
        "symbol": "USD_JPY",
        "direction": 1,
        "quantity": Decimal("1"),
        "entry_ms": at(0, 9, 1),
        "exit_ms": at(1, 9),
        "entry_price": Decimal("1"),
        "exit_price": Decimal("1"),
        "fee_yen": Decimal("0"),
        "pnl_yen": Decimal("12"),
        "reason": "horizon",
        "exit_day": DAY,
    }
    second = [
        Row("daily", daily | {"day": DAY, "realized_yen": Decimal("12"), "trades": 1}),
        Row("trades", shared | trade),
    ]
    found = []
    with PaperStore(tmp_path / "paper.sqlite") as paper:
        run_id = paper.start_run(1, "test", {})
        paper.append(run_id, first + second)
        for day in (DAY - 1, DAY):
            path = write_daily_report(paper, day, tmp_path)
            with path.open(encoding="utf-8-sig", newline="") as file:
                found += list(csv.DictReader(file))
    columns = ("realized_yen", "mark_yen", "carry_yen", "day_pnl_yen")
    assert [tuple(row[name] for name in columns) for row in found] == [
        ("0", "-30", "-5", "-35"),
        ("12", "0", "0", "47"),
    ]


# {
#   "責務": {"mark_values": "評価か費用の行の値を作る"},
#   "処理": ["種類、日、円の値を入れる"],
#   "引数": {"kind": "markかcarry", "day": "取引日", "amount": "円"},
#   "戻り値": {"values": "marksの値"}
# }
def mark_values(kind, day, amount):
    return {"kind": kind, "day": day, "ts_ms": at(1, 7), "amount_yen": Decimal(amount)}


# {
#   "責務": {
#     "test_day_position_marks_through_the_runner":
#       "常駐の日の締めで評価と費用の行ができることを確認する"
#   },
#   "処理": ["1日後の建玉を持って締めをまたぎ、記録とCSVを調べる"],
#   "引数": {"env": "テストの環境"},
#   "戻り値": []
# }
def test_day_position_marks_through_the_runner(env):
    market = open_market_readonly(env.db)
    clock = Clock(START)
    anytime = Options("market", 0.0, (), 0.02, day_entry="any")
    try:
        with PaperStore(env.paper) as paper:
            run_id = paper.start_run(START, "test", {})
            state = env.state(paper, market, START, clock, config=make_config(lot_sizes={}))
            # 合成の価格の欠けより後の、1時に建てる
            pred_ms = at(1, 1)
            item = signal(pred_ms, version="held", horizon_min=11440, stop_width=50.0, price=150.0)
            paper.append(run_id, state.accounts["judge"].on_signals([(item, anytime)], state.rates))
            state.cursors["gmo_fx:USD_JPY"] = pred_ms - MINUTE_MS
            state.next_minute = state.live_from_ms = pred_ms - MINUTE_MS
            while state.next_minute < at(1, 7, 2):
                clock.now_ms = state.next_minute + MINUTE_MS + 10_000
                paper.append(run_id, process_minute(state, state.next_minute))
            path = write_daily_report(paper, DAY - 1, env.folder / "reports")
    finally:
        market.close()
    found = query(env.paper, "SELECT * FROM marks WHERE version='held' ORDER BY kind DESC")
    assert [(row["account"], row["kind"], row["day"]) for row in found] == [
        ("judge", "mark", DAY - 1),
        ("judge", "carry", DAY - 1),
    ]
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = {row["account"]: row for row in csv.DictReader(file)}
    judge = rows["judge"]
    assert Decimal(judge["mark_yen"]) == Decimal(found[0]["amount_yen"])
    assert Decimal(judge["day_pnl_yen"]) == Decimal(judge["realized_yen"]) + sum(
        Decimal(row["amount_yen"]) for row in found
    )


# {
#   "責務": {
#     "test_runner_passes_the_position_mode": "常駐が建玉の数え方を口座に渡すことを確認する"
#   },
#   "処理": ["口座の呼び出しを記録して、口座ごとの数え方を調べる"],
#   "引数": {"env": "テストの環境", "monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_runner_passes_the_position_mode(env, monkeypatch):
    choose(env, {}, config={"position_mode": "horizon"})
    seen = {}
    original = PaperAccount.on_signals

    # {
    #   "責務": {"spy": "口座ごとの数え方を記録して、本物を呼ぶ"},
    #   "処理": ["口座の名前と数え方を残す"],
    #   "引数": {"account": "口座", "args": "元の引数", "kwargs": "元の名前付きの引数"},
    #   "戻り値": {"rows": "元の結果"}
    # }
    def spy(account, *args, **kwargs):
        seen[account.spec.name] = kwargs.get("position_mode", "symbol")
        return original(account, *args, **kwargs)

    monkeypatch.setattr(PaperAccount, "on_signals", spy)
    run(env, START, START + 6 * MINUTE_MS)
    assert (seen["judge"], seen["research"]) == ("horizon", "horizon")
    assert seen["symbol:gmo_fx:USD_JPY"] == "symbol"


# {
#   "責務": {
#     "test_old_ledger_stops_the_command_once":
#       "古い形の記録では、仮想取引が理由を1回だけ示して終わることを確認する"
#   },
#   "処理": [
#     "注文の表の列を除いた記録で、常駐の待ちに入ると失敗する条件でコマンドを実行する",
#     "再開の待ちがなく、終了コードが1で、ログと標準エラーに1回ずつ出ることを調べる"
#   ],
#   "引数": {
#     "tmp_path": "一時フォルダ", "monkeypatch": "差し替え", "env": "テストの環境",
#     "caplog": "ログの記録", "capsys": "画面の出力"
#   },
#   "戻り値": []
# }
def test_old_ledger_stops_the_command_once(tmp_path, monkeypatch, env, caplog, capsys):
    PaperStore(env.paper).close()
    with closing(sqlite3.connect(env.paper)) as db, db:
        db.execute("ALTER TABLE orders DROP COLUMN repredict")
    config = DEFAULT_TOML.read_text(encoding="utf-8")
    config = config.replace("data/fx_trader.sqlite3", env.db.as_posix())
    config = config.replace("data/paper.sqlite", env.paper.as_posix())
    path = tmp_path / "config.toml"
    path.write_text(config, encoding="utf-8")

    # {
    #   "責務": {"no_restart": "再開の待ちに入ったら失敗にする"},
    #   "処理": ["失敗を送出する"],
    #   "引数": {"seconds": "待つ秒数"},
    #   "戻り値": []
    # }
    def no_restart(seconds):
        raise AssertionError("再開しようとしました")

    # {
    #   "責務": {"no_wait": "分の待ちに入ったら失敗にして、常駐が動き続けないようにする"},
    #   "処理": ["失敗を送出する"],
    #   "引数": {"stop": "停止の指示", "seconds": "秒数"},
    #   "戻り値": []
    # }
    async def no_wait(stop, seconds):
        raise AssertionError("常駐が始まりました")

    monkeypatch.setattr(cli.time, "sleep", no_restart)
    monkeypatch.setattr(runner, "_wait", no_wait)
    monkeypatch.setattr(runner, "prepare_step", lambda state: False)
    monkeypatch.setattr(runner, "limit_resources", lambda: None)
    monkeypatch.setattr(cli, "_setup_log", lambda log: None)
    predict = DEFAULT_TOML.parent / "predict.toml"
    code = cli.main(["--config", str(path), "--predict-config", str(predict), "paper"])
    assert code == 1
    errors = [item for item in caplog.records if item.levelno >= logging.ERROR]
    assert len(errors) == 1 and "repredict" in errors[0].getMessage()
    assert capsys.readouterr().err.count("repredict") == 1


# {
#   "責務": {
#     "test_stale_day_position_is_closed_through_the_runner":
#       "足が届かないままの1日後の建玉を、常駐が4日後に決済することを確認する"
#   },
#   "処理": [
#     "1日後の建玉を建て、足の終わりより後で、決済の時刻の4日後の直前まで進める",
#     "直前の分では残り、期限の分で、最後の足の値の理由gapの取引になることを調べる"
#   ],
#   "引数": {"env": "テストの環境"},
#   "戻り値": []
# }
def test_stale_day_position_is_closed_through_the_runner(env):
    market = open_market_readonly(env.db)
    clock = Clock(START)
    anytime = Options("market", 0.0, (), 0.02, day_entry="any")
    sql = "SELECT * FROM trades WHERE version='held'"
    try:
        with PaperStore(env.paper) as paper:
            run_id = paper.start_run(START, "test", {})
            state = env.state(paper, market, START, clock, config=make_config(lot_sizes={}))
            pred_ms = at(1, 1)
            item = signal(pred_ms, version="held", horizon_min=11440, stop_width=50.0, price=150.0)
            paper.append(run_id, state.accounts["judge"].on_signals([(item, anytime)], state.rates))
            state.cursors["gmo_fx:USD_JPY"] = pred_ms - MINUTE_MS
            state.next_minute = pred_ms - MINUTE_MS
            # 予測はしない
            state.live_from_ms = at(30, 0)

            # {
            #   "責務": {"step": "次の1分を処理して保存する"},
            #   "処理": ["時計を進めて処理する"],
            #   "引数": {},
            #   "戻り値": []
            # }
            def step():
                clock.now_ms = state.next_minute + MINUTE_MS + 10_000
                paper.append(run_id, process_minute(state, state.next_minute))

            while state.next_minute < pred_ms + 5 * MINUTE_MS:
                step()
            (filled,) = query(
                env.paper,
                "SELECT ts_ms FROM order_events WHERE version='held' AND status='filled'"
                " AND account='judge'",
            )
            # 決済の時刻は約定の足の1分前から1日後で、市場が開いている金曜。足はその前に終わる
            deadline_ms = filled["ts_ms"] - MINUTE_MS + DAY_MS
            assert END < deadline_ms
            limit_ms = deadline_ms + 4 * DAY_MS
            state.next_minute = limit_ms - MINUTE_MS
            step()
            assert query(env.paper, sql) == []
            assert state.accounts["judge"].open_keys()
            step()
            held = state.accounts["judge"].open_keys()
    finally:
        market.close()
    (trade,) = query(env.paper, sql)
    assert (trade["reason"], trade["exit_ms"]) == ("gap", limit_ms)
    assert not held


# {
#   "責務": {"test_version_macro_reads_the_aux_database": "日足を読む保存先を確認する"},
#   "処理": ["版の群と補助の保存先の有無を変えて、読む保存先と期間を調べる"],
#   "引数": {"monkeypatch": "差し替え", "tmp_path": "フォルダ"},
#   "戻り値": []
# }
def test_version_macro_reads_the_aux_database(monkeypatch, tmp_path):
    seen = []

    # {
    #   "責務": {"load": "読み込みの代わりに、渡された保存先と期間を残す"},
    #   "処理": ["保存先と期間を残す"],
    #   "引数": {"meta": "版の情報", "store": "保存先", "start_ms": "開始", "end_ms": "終了"},
    #   "戻り値": {"value": "目印"}
    # }
    def load(meta, store, start_ms, end_ms):
        seen.append((store, start_ms, end_ms))
        return "series"

    monkeypatch.setattr(runner, "version_macro", load)
    aux = tmp_path / "macro_aux.sqlite3"
    with Store(aux):
        pass
    plain = {"step_min": 5}
    meta = plain | {"feature_groups": ["macro"]}
    market = object()
    state = SimpleNamespace(market=market, macro_path=aux)
    assert runner._version_macro(state, plain, END) is None
    assert seen == []
    assert runner._version_macro(state, meta, END) == "series"
    store, start_ms, end_ms = seen[0]
    assert isinstance(store, Store)
    assert start_ms < end_ms == END
    # 補助の保存先がなければ、価格の保存先を読む
    for missing in (None, tmp_path / "none.sqlite3"):
        state = SimpleNamespace(market=market, macro_path=missing)
        assert runner._version_macro(state, meta, END) == "series"
        assert seen[-1][0] is market
    assert not (tmp_path / "none.sqlite3").exists()


# {
#   "責務": {"test_prediction_receives_macro": "予測の関数に日足が渡ることを確認する"},
#   "処理": ["読み込みを目印に差し替えて動かし、予測の関数の引数を調べる"],
#   "引数": {"env": "環境", "monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_prediction_receives_macro(env, monkeypatch):
    sentinel = {}
    seen = []
    original = runner.predict_from_series

    # {
    #   "責務": {"spy": "予測の関数に渡された日足を残して、本物を呼ぶ"},
    #   "処理": ["macroを取り出して残し、残りの引数で予測する"],
    #   "引数": {"args": "位置の引数", "kwargs": "名前の引数"},
    #   "戻り値": {"signal": "合図"}
    # }
    def spy(*args, **kwargs):
        seen.append(kwargs.pop("macro", None))
        return original(*args, **kwargs)

    monkeypatch.setattr(runner, "_version_macro", lambda state, meta, pred_ms: sentinel)
    monkeypatch.setattr(runner, "predict_from_series", spy)
    run(env, START, START + 20 * MINUTE_MS)
    assert seen
    assert all(found is sentinel for found in seen)


# {
#   "責務": {"test_run_paper_passes_the_macro_database": "補助の保存先の受け渡しを確認する"},
#   "処理": ["復帰の処理を差し替えて、引数を調べる"],
#   "引数": {"env": "環境", "monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_run_paper_passes_the_macro_database(env, monkeypatch):
    seen = {}

    # {
    #   "責務": {"Seen": "引数を調べた後に本体を止める目印"},
    #   "フィールド": {}
    # }
    class Seen(Exception):
        pass

    # {
    #   "責務": {"fake": "復帰の処理の代わりに、引数を残して止める"},
    #   "処理": ["名前の引数を残して、目印の例外を送る"],
    #   "引数": {"args": "位置の引数", "kwargs": "名前の引数"},
    #   "戻り値": []
    # }
    def fake(*args, **kwargs):
        seen.update(kwargs)
        raise Seen

    monkeypatch.setattr(runner, "recover", fake)
    with pytest.raises(Seen):
        drive(env, monkeypatch, at(1, 6, 45), at(1, 7, 5))
    assert seen["macro_path"] == load_config(DEFAULT_TOML).yahoo_aux_db_path
