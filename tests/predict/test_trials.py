import time
from datetime import UTC, datetime

import numpy as np
import pytest

from fx_trader.predict import trials
from fx_trader.predict.trials import (
    HoldoutUsed,
    NotEnoughHistory,
    StaleHistory,
    holdout_start,
    use_holdout,
)
from fx_trader.storage import Store

DAY_MS = 86_400_000
LAST_MS = 1_000 * DAY_MS


@pytest.fixture
def path(tmp_path):
    return tmp_path / "t.sqlite3"


@pytest.fixture
def store(path):
    with Store(path) as opened:
        yield opened


# {
#   "責務": {"fixed_start": "開発の期間の長さを求めずに、境目を読むか保存する"},
#   "処理": ["最後の時刻を現在の時刻にして呼ぶ"],
#   "引数": {
#     "store": "保存先",
#     "symbol": "銘柄",
#     "horizon_min": "予想の時間幅(分)",
#     "last_ts_ms": "最後の予測の時刻",
#     "holdout_days": "最終確認用の日数"
#   },
#   "戻り値": {"start_ms": "境目"}
# }
def fixed_start(store, symbol, horizon_min, last_ts_ms, holdout_days):
    # 開発の期間の長さを求めずに、境目を読むか保存する
    return holdout_start(
        store,
        symbol,
        horizon_min,
        first_ts_ms=0,
        last_ts_ms=last_ts_ms,
        holdout_days=holdout_days,
        development_days=0,
        now_ms=last_ts_ms,
    )


def open_boundary(store, symbol="USD_JPY", horizon_min=15, start_ms=0):
    # 日数を0にして、指定の時刻を境目にする
    fixed_start(store, symbol, horizon_min, start_ms, 0)


def record(**changes):
    return {
        "symbol": "USD_JPY",
        "horizon_min": 15,
        "source": "gmo_fx",
        "features": ["ret_5", "rsi"],
        "method": "logistic",
        "settings": {"threshold": 0.55, "train_days": 365},
        "result": {"count": 12, "pnl": -0.001, "interval": None, "note": "失敗の理由"},
        **changes,
    }


def test_trial_record(path):
    before = datetime.now(UTC).replace(microsecond=0)
    with Store(path) as store:
        first = store.save_trial(record())
        second = store.save_trial(record(source="fxcm"))
    assert second > first
    with Store(path) as reopened:
        saved = reopened.trials()
    assert [trial["id"] for trial in saved] == [first, second]
    assert [trial["source"] for trial in saved] == ["gmo_fx", "fxcm"]
    assert {key: saved[0][key] for key in record()} == record()
    logged = datetime.fromisoformat(saved[0]["logged_at"])
    assert before <= logged <= datetime.now(UTC)


def test_saved_id_and_time_are_not_taken_from_the_record(store):
    number = store.save_trial(record(id=999, logged_at="2000-01-01T00:00:00+00:00"))
    saved = store.trials()[0]
    assert saved["id"] == number != 999
    assert not saved["logged_at"].startswith("2000")


def test_trial_that_cannot_be_written_is_not_saved(store):
    with pytest.raises(TypeError):
        store.save_trial(record(result={"value": object()}))
    assert store.trials() == []


def test_holdout_once(path):
    with Store(path) as store:
        open_boundary(store)
        use_holdout(store, "v1", "USD_JPY", 15, 1000, 2000)
        with pytest.raises(HoldoutUsed):
            use_holdout(store, "v1", "USD_JPY", 15, 1000, 2000)
    # 開き直しても、使った記録は残る
    with Store(path) as reopened:
        with pytest.raises(HoldoutUsed):
            use_holdout(reopened, "v2", "USD_JPY", 15, 1000, 2000)


@pytest.mark.parametrize(("start", "end"), [(500, 1001), (1999, 3000), (1200, 1300), (0, 5000)])
def test_overlapping_period_is_refused(store, start, end):
    open_boundary(store)
    use_holdout(store, "v1", "USD_JPY", 15, 1000, 2000)
    with pytest.raises(HoldoutUsed):
        use_holdout(store, "v2", "USD_JPY", 15, start, end)


def test_version_is_checked_only_once(store):
    open_boundary(store)
    use_holdout(store, "v1", "USD_JPY", 15, 1000, 2000)
    with pytest.raises(HoldoutUsed):
        use_holdout(store, "v1", "USD_JPY", 15, 3000, 4000)


def test_new_period_or_other_pair_is_allowed(store):
    open_boundary(store)
    open_boundary(store, "EUR_JPY")
    open_boundary(store, "USD_JPY", 60)
    use_holdout(store, "v1", "USD_JPY", 15, 1000, 2000)
    # 終わりは含まないので、隣り合う期間は重ならない
    use_holdout(store, "v2", "USD_JPY", 15, 2000, 3000)
    # 使った期間より古い期間は、重ならなくても使えない
    with pytest.raises(HoldoutUsed):
        use_holdout(store, "v3", "USD_JPY", 15, 0, 1000)
    use_holdout(store, "v4", "EUR_JPY", 15, 1000, 2000)
    use_holdout(store, "v5", "USD_JPY", 60, 1000, 2000)


def test_refused_use_is_not_recorded(store):
    open_boundary(store)
    use_holdout(store, "v1", "USD_JPY", 15, 1000, 2000)
    with pytest.raises(HoldoutUsed):
        use_holdout(store, "v2", "USD_JPY", 15, 1500, 2500)
    # 拒否した期間と版は、重ならなければ後で使える
    use_holdout(store, "v2", "USD_JPY", 15, 2000, 2500)


@pytest.mark.parametrize(("start", "end"), [(1000, 1000), (2000, 1000)])
def test_empty_period_is_refused(store, start, end):
    open_boundary(store)
    with pytest.raises(ValueError):
        use_holdout(store, "v1", "USD_JPY", 15, start, end)
    use_holdout(store, "v1", "USD_JPY", 15, 1000, 2000)


def test_period_from_numpy_times(store):
    open_boundary(store)
    # 行の時刻から取り出した値は、numpyの整数
    use_holdout(store, "v1", "USD_JPY", np.int64(15), np.int64(1000), np.int64(2000))
    with pytest.raises(HoldoutUsed):
        use_holdout(store, "v2", "USD_JPY", 15, 1999, 3000)


def test_older_period_is_refused(store):
    open_boundary(store)
    use_holdout(store, "v1", "USD_JPY", 15, 1000, 2000)
    use_holdout(store, "v2", "USD_JPY", 15, 3000, 4000)
    # 一度も使っていなくても、使い済みの期間より前や間は使えない
    for start, end in ((0, 500), (2000, 3000), (3999, 5000)):
        with pytest.raises(HoldoutUsed):
            use_holdout(store, "v3", "USD_JPY", 15, start, end)
    use_holdout(store, "v3", "USD_JPY", 15, 4000, 5000)


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("BTC", "BTC_JPY"),
        ("BTC_JPY", "FX_BTC_JPY"),
        ("fx_btc_jpy", "btc"),
        ("ETH", "eth_jpy"),
        ("USD_JPY", "usd_jpy"),
    ],
)
def test_same_market_shares_claims(store, first, second):
    open_boundary(store, first)
    use_holdout(store, "v1", first, 15, 1000, 2000)
    with pytest.raises(HoldoutUsed):
        use_holdout(store, "v2", second, 15, 1000, 2000)


def test_other_markets_do_not_share_claims(store):
    for number, symbol in enumerate(("BTC", "ETH", "USD_JPY", "EUR_JPY", "EUR_USD")):
        open_boundary(store, symbol)
        use_holdout(store, f"v{number}", symbol, 15, 1000, 2000)


@pytest.mark.parametrize("empty", ["", "  "])
def test_empty_version_or_symbol_is_refused(store, empty):
    with pytest.raises(ValueError):
        use_holdout(store, empty, "USD_JPY", 15, 1000, 2000)
    with pytest.raises(ValueError):
        use_holdout(store, "v1", empty, 15, 1000, 2000)
    with pytest.raises(ValueError):
        fixed_start(store, empty, 15, LAST_MS, 90)
    # 拒否した呼び出しは記録しない
    open_boundary(store)
    use_holdout(store, "v1", "USD_JPY", 15, 1000, 2000)


# {
#   "責務": {
#     "test_sources_with_different_ends_get_the_same_boundary":
#       "取得元の終わりが違っても、近い候補では同じ境目になることを確かめる"
#   },
#   "処理": ["別の銘柄名と終わりで読み、開き直しても調べる"],
#   "引数": {"path": "保存先のファイル"},
#   "戻り値": []
# }
def test_sources_with_different_ends_get_the_same_boundary(path):
    with Store(path) as store:
        first = fixed_start(store, "BTC", 15, LAST_MS, 90)
        assert first == LAST_MS - 90 * DAY_MS
        for symbol, last in (("BTC_JPY", LAST_MS + 30 * DAY_MS), ("fx_btc_jpy", 5 * DAY_MS)):
            assert fixed_start(store, symbol, 15, last, 90) == first
    # 開き直しても、日数を変えても、候補が30日以内なら境目は変わらない
    with Store(path) as reopened:
        assert fixed_start(reopened, "BTC_JPY", 15, LAST_MS + DAY_MS, 61) == first


def test_boundary_is_kept_for_each_market_and_horizon(store):
    fixed_start(store, "USD_JPY", 15, LAST_MS, 90)
    later = LAST_MS + 10 * DAY_MS
    assert fixed_start(store, "USD_JPY", 60, later, 90) == later - 90 * DAY_MS
    assert fixed_start(store, "EUR_JPY", 15, later, 90) == later - 90 * DAY_MS


# {
#   "責務": {
#     "test_boundary_advances_after_the_period_is_used":
#       "使った期間より後に境目が進むことを確かめる"
#   },
#   "処理": ["期間を使ってから、新しいデータで境目を読む"],
#   "引数": {
#     "path": "保存先のファイル",
#     "newer_days": "新しいデータの日数",
#     "expected_days": "期待する境目の日"
#   },
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("newer_days", "expected_days"),
    [
        # 新しいデータが少ないので、使った期間の終わりが境目になる
        (30, 1000),
        # 新しいデータが十分にあるので、最後の90日が境目になる
        (200, 1110),
    ],
)
def test_boundary_advances_after_the_period_is_used(path, newer_days, expected_days):
    newer = LAST_MS + newer_days * DAY_MS
    with Store(path) as store:
        first = fixed_start(store, "BTC", 15, LAST_MS, 90)
        use_holdout(store, "v1", "BTC_JPY", 15, first, LAST_MS)
        # 別の組の使用では、使っていない組の境目は使用の記録で動かない
        fixed_start(store, "ETH", 15, LAST_MS, 90)
        assert fixed_start(store, "ETH", 15, LAST_MS + 30 * DAY_MS, 90) == first
        advanced = fixed_start(store, "BTC", 15, newer, 90)
        assert advanced == expected_days * DAY_MS
    with Store(path) as reopened:
        # 使用の記録がある組は、使った期間より後まで使うまで、境目を動かさない
        assert fixed_start(reopened, "BTC", 15, newer + 500 * DAY_MS, 90) == advanced
        use_holdout(reopened, "v2", "BTC", 15, advanced, advanced + DAY_MS)


# {
#   "責務": {
#     "test_unused_boundary_moves_only_far_forward":
#       "未使用の境目は30日を超えて新しい場合だけ進むことを確かめる"
#   },
#   "処理": ["最後の時刻を変えて、境目と通知を調べる"],
#   "引数": {
#     "path": "保存先のファイル",
#     "newer_ms": "最後の時刻の進み",
#     "moves": "境目が動く場合はTrue"
#   },
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("newer_ms", "moves"),
    [
        (30 * DAY_MS, False),
        (30 * DAY_MS + 1, True),
        (400 * DAY_MS, True),
        # 古いデータでは後ろに戻さない
        (-400 * DAY_MS, False),
    ],
)
def test_unused_boundary_moves_only_far_forward(path, newer_ms, moves):
    changes = []
    with Store(path) as store:
        first = start_with_history(store, 0, on_change=lambda *item: changes.append(item))
        assert changes == [(None, first)]
        later = LAST_MS + newer_ms
        result = start_with_history(store, 0, later, on_change=lambda *item: changes.append(item))
    assert result == (later - 90 * DAY_MS if moves else first)
    assert changes[1:] == ([(first, result)] if moves else [])
    with Store(path) as reopened:
        assert start_with_history(reopened, 0, LAST_MS - DAY_MS) == result


# {
#   "責務": {
#     "test_moved_boundary_refuses_the_old_period":
#       "進んだ境目より前の期間を断り、再学習を案内することを確かめる"
#   },
#   "処理": ["境目を進めて、古い期間と使い済みの版を使う"],
#   "引数": {"store": "保存先"},
#   "戻り値": []
# }
def test_moved_boundary_refuses_the_old_period(store):
    first = start_with_history(store, 0)
    moved = start_with_history(store, 0, LAST_MS + 31 * DAY_MS)
    with pytest.raises(HoldoutUsed, match="再学習"):
        use_holdout(store, "old", "USD_JPY", 15, first, LAST_MS)
    # 拒否した使用は記録しない。現在の境目から始まる期間は使える
    use_holdout(store, "old", "USD_JPY", 15, moved, moved + DAY_MS)
    # 使い済みの拒否は、再学習の案内ではない
    with pytest.raises(HoldoutUsed) as caught:
        use_holdout(store, "old", "USD_JPY", 15, moved + DAY_MS, moved + 2 * DAY_MS)
    assert "再学習" not in str(caught.value)


# {
#   "責務": {
#     "test_stale_data_saves_no_boundary": "古いデータでは最初の境目を保存しないことを確かめる"
#   },
#   "処理": ["14日の前後の時刻で呼ぶ"],
#   "引数": {"path": "保存先のファイル"},
#   "戻り値": []
# }
def test_stale_data_saves_no_boundary(path):
    with Store(path) as store:
        with pytest.raises(StaleHistory, match="gmo_fx"):
            start_with_history(store, 0, now_ms=LAST_MS + 14 * DAY_MS + 1)
        assert store.load_checkpoint("holdout_start:USD_JPY:15") is None
        # ちょうど14日前の足は、新しい足として扱う
        first = start_with_history(store, 0, now_ms=LAST_MS + 14 * DAY_MS)
        assert first == LAST_MS - 90 * DAY_MS


# {
#   "責務": {
#     "test_stale_data_does_not_move_the_boundary":
#       "古いデータでは保存した境目を動かさないことを確かめる"
#   },
#   "処理": ["使用の有無を変えて、古いデータで読む"],
#   "引数": {"store": "保存先", "used": "期間を使った後の場合はTrue"},
#   "戻り値": []
# }
@pytest.mark.parametrize("used", [False, True])
def test_stale_data_does_not_move_the_boundary(store, used):
    first = start_with_history(store, 0)
    if used:
        use_holdout(store, "v1", "USD_JPY", 15, first, LAST_MS)
    changes = []
    later = LAST_MS + 200 * DAY_MS
    result = start_with_history(
        store,
        0,
        later,
        now_ms=later + 15 * DAY_MS,
        on_change=lambda *item: changes.append(item),
    )
    assert (result, changes) == (first, [])


def test_boundary_from_numpy_times(store):
    value = fixed_start(store, "USD_JPY", np.int64(15), np.int64(LAST_MS), np.int64(90))
    assert type(value) is int
    assert value == LAST_MS - 90 * DAY_MS


def test_claim_without_boundary_is_refused(store):
    with pytest.raises(HoldoutUsed):
        use_holdout(store, "v1", "USD_JPY", 15, 1000, 2000)
    # 別の市場や時間幅の境目では使えない
    open_boundary(store, "EUR_JPY")
    open_boundary(store, "USD_JPY", 60)
    with pytest.raises(HoldoutUsed):
        use_holdout(store, "v1", "USD_JPY", 15, 1000, 2000)
    # 拒否した使用は記録していないので、境目を保存すれば同じ版と期間を使える
    open_boundary(store)
    use_holdout(store, "v1", "USD_JPY", 15, 1000, 2000)


@pytest.mark.parametrize(("start", "end"), [(0, 500), (0, 1000), (999, 2000)])
def test_claim_before_the_boundary_is_refused(path, start, end):
    with Store(path) as store:
        open_boundary(store, "BTC", start_ms=1000)
    with Store(path) as reopened:
        with pytest.raises(HoldoutUsed):
            use_holdout(reopened, "v1", "BTC_JPY", 15, start, end)
        # 境目ちょうどから始まる期間は使える
        use_holdout(reopened, "v1", "BTC_JPY", 15, 1000, 2000)


# {
#   "責務": {"start_with_history": "開発の期間を調べる条件で、境目を読むか保存する"},
#   "処理": ["90日の最終確認と425日の開発の期間で呼ぶ"],
#   "引数": {
#     "store": "保存先",
#     "first_ts_ms": "最初の予測の時刻",
#     "last_ts_ms": "最後の予測の時刻",
#     "now_ms": "現在の時刻。Noneは最後の時刻",
#     "on_change": "境目を保存した場合に呼ぶ関数"
#   },
#   "戻り値": {"start_ms": "境目"}
# }
def start_with_history(store, first_ts_ms, last_ts_ms=LAST_MS, *, now_ms=None, on_change=None):
    return holdout_start(
        store,
        "USD_JPY",
        15,
        first_ts_ms=first_ts_ms,
        last_ts_ms=last_ts_ms,
        holdout_days=90,
        development_days=425,
        now_ms=last_ts_ms if now_ms is None else now_ms,
        on_change=on_change,
    )


@pytest.mark.parametrize("first_ts_ms", [LAST_MS - 100 * DAY_MS, LAST_MS - 515 * DAY_MS + 1])
def test_short_history_saves_no_boundary(path, first_ts_ms):
    with Store(path) as store:
        with pytest.raises(NotEnoughHistory):
            start_with_history(store, first_ts_ms)
        with pytest.raises(HoldoutUsed):
            use_holdout(store, "v1", "USD_JPY", 15, LAST_MS - DAY_MS, LAST_MS)
    # 何も保存していないので、データが増えた後の呼び出しが最初の境目になる
    with Store(path) as reopened:
        later = LAST_MS + 500 * DAY_MS
        assert start_with_history(reopened, first_ts_ms, later) == later - 90 * DAY_MS


def test_history_of_exactly_the_required_length_is_enough(store):
    assert start_with_history(store, LAST_MS - 515 * DAY_MS) == LAST_MS - 90 * DAY_MS


def test_stored_boundary_is_returned_for_shorter_data(store):
    first = start_with_history(store, 0)
    assert start_with_history(store, LAST_MS - DAY_MS) == first


def test_last_time_in_the_future_saves_no_boundary(store, monkeypatch):
    monkeypatch.setattr(trials, "_now_ms", lambda: LAST_MS)
    with pytest.raises(ValueError):
        start_with_history(store, 0, LAST_MS + 1)
    assert start_with_history(store, 0, LAST_MS) == LAST_MS - 90 * DAY_MS
    # 保存した後も、未来の時刻は受け付けない
    with pytest.raises(ValueError):
        start_with_history(store, 0, LAST_MS + 1)


def test_claim_ending_in_the_future_is_refused(store, monkeypatch):
    monkeypatch.setattr(trials, "_now_ms", lambda: LAST_MS)
    open_boundary(store)
    with pytest.raises(ValueError):
        use_holdout(store, "v1", "USD_JPY", 15, 1000, LAST_MS + DAY_MS + 1)
    # 拒否した使用は記録しない。現在の1日後ちょうどまでは使える
    use_holdout(store, "v1", "USD_JPY", 15, 1000, LAST_MS + DAY_MS)


def test_current_time_is_used_for_the_future_check(store):
    now = time.time_ns() // 1_000_000
    open_boundary(store)
    with pytest.raises(ValueError):
        use_holdout(store, "v1", "USD_JPY", 15, 1000, now + 2 * DAY_MS)
    with pytest.raises(ValueError):
        fixed_start(store, "EUR_JPY", 15, now + DAY_MS, 90)
    use_holdout(store, "v1", "USD_JPY", 15, 1000, now)


def test_selection_period_is_claimed_once_per_key(store):
    # 組み合わせの鍵と同じ期間は、2回目を拒否する
    assert store.claim_selection_period("portfolio:abc", 0, 10 * DAY_MS) is True
    assert store.claim_selection_period("portfolio:abc", 0, 10 * DAY_MS) is False
    # 終わりが1分ずれても期間が重なるので、同じ組み合わせは拒否する
    assert store.claim_selection_period("portfolio:abc", 0, 10 * DAY_MS + 60_000) is False
    # 期間が重ならなければ、同じ鍵でも使える
    assert store.claim_selection_period("portfolio:abc", 10 * DAY_MS, 20 * DAY_MS) is True
    # 別の組み合わせは、同じ期間でも使える
    assert store.claim_selection_period("portfolio:def", 0, 10 * DAY_MS) is True


def test_selection_records_do_not_move_the_holdout_boundary(store):
    candidate = LAST_MS - 90 * DAY_MS
    earliest = 0
    kwargs = {"fresh": True, "move_after_ms": 30 * DAY_MS}
    first = store.advance_holdout_boundary("USD_JPY", 15, candidate, earliest, **kwargs)
    assert first == (None, candidate)
    # 組み合わせの確かめる期間は、市場の使用の記録ではないので境目を動かさない
    assert store.claim_selection_period("portfolio:abc", 0, candidate + 40 * DAY_MS) is True
    later = store.advance_holdout_boundary(
        "USD_JPY", 15, candidate + 10 * DAY_MS, earliest, **kwargs
    )
    assert later == (candidate, candidate)
