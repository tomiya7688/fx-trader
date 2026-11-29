from alloc_data import D0, at, cfg, pair, trade, trades

from fx_trader.allocation.scoring import score_symbols

NOW = at(D0 + 30, 0)
LAST = D0 + 29


def score(symbol, items, pairs=(), config=None, as_of=NOW):
    return score_symbols([symbol], items, list(pairs), as_of, config or cfg())[symbol]


def test_better_pnl_gives_higher_trust():
    good = score("A", trades("A", 100, 20, LAST))
    bad = score("B", trades("B", -100, 20, LAST))
    mixed = score("C", trades("C", 100, 10, LAST) + trades("C", -100, 10, LAST - 1))
    assert good.trust > mixed.trust > bad.trust
    assert good.count == 20
    assert good.trust > 0 > bad.trust


def test_few_trades_shrink_toward_zero():
    one = score("A", trades("A", 100, 1, LAST))
    many = score("A", trades("A", 100, 30, LAST, spread_days=20))
    assert 0 < one.trust < many.trust < 1
    assert one.count == 1


def test_symbol_without_history_has_zero_trust_and_count():
    empty = score("A", [])
    assert (empty.count, empty.trust) == (0, 0.0)


def test_future_records_are_not_used():
    before = score("A", trades("A", 100, 12, LAST))
    future = [trade("A", D0 + 40, -5000, seq=n) for n in range(30)]
    after = score("A", trades("A", 100, 12, LAST) + future)
    assert after == before
    # 結果が確定する前の予想は使わない: 結果の時刻が見直しより後なら除く
    early = pair("A", LAST, True)
    late = pair("A", D0 + 30, False)
    assert late[1].resolved_ms > NOW
    base = score("A", [], [early])
    assert score("A", [], [early, late]) == base
    # 予測の時刻が過去でも、結果が見直しの後に確定するなら使わない
    straddle = pair("A", D0 + 30, False)
    assert straddle[0].ts_ms < straddle[1].resolved_ms
    assert score("A", [], [early, straddle], as_of=straddle[0].ts_ms + 1) == score(
        "A", [], [early], as_of=straddle[0].ts_ms + 1
    )


def test_record_at_the_review_time_is_used():
    assert score("A", trades("A", 10, 1, LAST), as_of=at(LAST, 3)).count == 1


def test_recent_losses_weigh_more_than_old_losses():
    config = cfg(half_life_days=5.0)
    recent_loss = trades("A", 100, 10, LAST - 20, 10) + trades("A", -100, 10, LAST, 10)
    old_loss = trades("A", -100, 10, LAST - 20, 10) + trades("A", 100, 10, LAST, 10)
    assert score("A", old_loss, config=config).trust > 0
    assert score("A", recent_loss, config=config).trust < 0


def test_records_outside_the_window_are_dropped():
    config = cfg(lookback_days=10)
    items = trades("A", 100, 10, LAST) + trades("A", -100, 40, LAST - 30, 30)
    result = score("A", items, config=config)
    assert result.count == 10
    assert result.trust > 0


def test_accuracy_raises_trust_and_misses_lower_it():
    hits = [pair("A", LAST - n % 5, True, seq=n) for n in range(30)]
    misses = [pair("A", LAST - n % 5, False, seq=n) for n in range(30)]
    assert score("A", [], hits).trust > 0 > score("A", [], misses).trust
    assert score("A", [], hits).accuracy_edge > 0


def test_other_symbols_and_accounts_are_ignored():
    items = trades("B", 100, 20, LAST) + [trade("A", LAST, 100, account="real")]
    assert score("A", items).count == 0


def test_account_id_limits_the_records_used_for_the_trust():
    mine = [trade("A", LAST - n, 100, seq=n, account_id="trend-01") for n in range(12)]
    theirs = [trade("A", LAST - n, -100, seq=n + 50) for n in range(12)]
    config = cfg(account_id="trend-01")
    only_mine = score("A", mine, config=config)
    assert only_mine.count == 12 and only_mine.trust > 0
    # 他の口座の取引が混ざっても、値は変わらない
    assert score("A", mine + theirs, config=config) == only_mine
    # 識別子を指定しなければ、全部の仮想口座を使う
    assert score("A", mine + theirs).count == 24
    # 予測の結果も、識別子で絞る
    ours = pair("A", LAST, True, account_id="trend-01")
    other = pair("A", LAST, False, seq=1)
    assert score("A", [], [ours, other], config=config) == score("A", [], [ours], config=config)
