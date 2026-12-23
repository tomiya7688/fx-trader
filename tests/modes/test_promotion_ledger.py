# ruff: noqa: E501  (JSON風コメントは日本語の長い文を含むため、行の長さの検査を外す)
import json
import statistics

import pytest
from modes_data import D0, ELIGIBLE_NOW, SYMBOL, VERSION, at, cfg, long_data, open_every_day

from fx_trader.modes import criteria
from fx_trader.modes.promotion import evaluate_candidate
from fx_trader.modes.promotion_ledger import (
    HoldoutSpent,
    LedgerBroken,
    LedgerConflict,
    LedgerError,
    PromotionLedger,
    build_mode_data,
    version_id,
)
from fx_trader.modes.state import make_reason, restore

REQUIREMENT = (20, 200)
CONTENT = {"symbol": SYMBOL, "method": "ma", "params": {"n": 5}, "cost": "canonical"}
PERIOD = "h1"


def _ledger(tmp_path):
    return PromotionLedger(tmp_path / "promotion" / "ledger.jsonl")


# {
#   "責務": {"_state": "版を固定した運用モードの状態を作る"},
#   "引数": {"version": "固定する版ID"},
#   "戻り値": {"state": "状態"}
# }
def _state(version):
    from fx_trader.ledger.records import ModeChange

    change = ModeChange(at(D0, 1), "all", "evaluation", make_reason("model", [f"{version}|same"]))
    return restore([change])


def _data(ledger, trades=(), *, state=None, symbols=(SYMBOL,)):
    state = state or _state(version_id(CONTENT))
    # この試験では版の名前を台帳の版IDと同じ値にして、台帳の判定だけを確かめる。
    # 名前から版IDを作る経路は tests/modes/test_model_identity.py で確かめる
    name = state.model_of(SYMBOL)[1]
    return build_mode_data(
        ledger,
        trades=list(trades),
        pairs=[],
        open_days=open_every_day(),
        state=state,
        symbols=symbols,
        model_ids={} if name is None else {name: name},
    )


# {
#   "責務": {
#     "test_version_id_is_stable_and_follows_content": "版IDは内容だけで決まり、キーの順に依らない"
#   },
#   "処理": ["同じ内容で作り直すと同じIDになる", "内容が違えばIDも違う", "IDは16文字の16進"],
#   "戻り値": []
# }
def test_version_id_is_stable_and_follows_content():
    reordered = dict(reversed(list(CONTENT.items())))
    assert version_id(CONTENT) == version_id(reordered)
    assert version_id(CONTENT) != version_id({**CONTENT, "method": "rsi"})
    assert len(version_id(CONTENT)) == 16
    int(version_id(CONTENT), 16)


# {
#   "責務": {
#     "test_missing_ledger_leaves_c6_and_c9_missing": "台帳が無ければ、試行と確認期間は無い扱いで欠損になる"
#   },
#   "処理": ["台帳のファイルが無い状態で、成績の元を作る", "C6とC9が欠損で、判定は合格にならない"],
#   "戻り値": []
# }
def test_missing_ledger_leaves_c6_and_c9_missing(tmp_path):
    data = _data(_ledger(tmp_path), long_data().trades, state=_state(VERSION))
    assert data.trials is None and data.var_sr is None and data.holdouts == {}
    found = evaluate_candidate(
        cfg(order_confirmed=True),
        _state(VERSION),
        SYMBOL,
        ELIGIBLE_NOW,
        data,
        REQUIREMENT,
        None,
        strict=True,
    )
    assert found.criteria["c1_hac"] == criteria.PASS
    assert found.criteria["c6_multiple"] == criteria.MISSING
    assert found.criteria["c9_holdout"] == criteria.MISSING
    assert found.eligible is False


# {
#   "責務": {
#     "test_trials_count_rows_and_use_their_sample_variance": "試行の数は記録の件数、分散は不偏の分散になる"
#   },
#   "処理": ["版を登録し、試行を3件記録する", "試行の数と分散を台帳から読む"],
#   "戻り値": []
# }
def test_trials_count_rows_and_use_their_sample_variance(tmp_path):
    ledger = _ledger(tmp_path)
    ledger.register_version(SYMBOL, CONTENT)
    version = version_id(CONTENT)
    sharpes = [0.1, 0.4, -0.2]
    for value in sharpes:
        ledger.register_trial("USD_JPY|1440|model|ma", version, value)
    data = _data(ledger)
    assert data.trials == 3
    assert data.var_sr == pytest.approx(statistics.variance(sharpes))


# {
#   "責務": {
#     "test_one_trial_has_no_variance_and_stays_missing": "試行が1件だけでは分散が出ず、C6は欠損のまま"
#   },
#   "処理": ["試行を1件記録し、分散が無いことを確かめる"],
#   "戻り値": []
# }
def test_one_trial_has_no_variance_and_stays_missing(tmp_path):
    ledger = _ledger(tmp_path)
    version = ledger.register_version(SYMBOL, CONTENT)
    ledger.register_trial("k", version, 0.3)
    data = _data(ledger)
    assert data.trials == 1 and data.var_sr is None
    assert (
        criteria.c6_status([0.1, -0.1, 0.2], data.trials, data.var_sr, 0.05)[0] == criteria.MISSING
    )


# {
#   "責務": {
#     "test_a_trial_needs_a_registered_version_and_a_finite_sharpe": "版が未登録、またはシャープが有限でない試行は記録しない"
#   },
#   "処理": ["版が無い試行を拒否する", "NaNの試行を拒否する", "台帳に何も書かれない"],
#   "戻り値": []
# }
def test_a_trial_needs_a_registered_version_and_a_finite_sharpe(tmp_path):
    ledger = _ledger(tmp_path)
    with pytest.raises(LedgerError):
        ledger.register_trial("k", "unknown", 0.1)
    version = ledger.register_version(SYMBOL, CONTENT)
    with pytest.raises(ValueError):
        ledger.register_trial("k", version, float("nan"))
    assert _data(ledger).trials is None


# {
#   "責務": {
#     "test_the_same_version_with_other_content_is_rejected": "同じ版IDで内容か銘柄が違う登録は拒否し、同じ登録は二重にしない"
#   },
#   "処理": ["同じ内容を2回登録しても1件のまま", "同じ版IDで銘柄が違う記録があれば拒否する"],
#   "戻り値": []
# }
def test_the_same_version_with_other_content_is_rejected(tmp_path):
    ledger = _ledger(tmp_path)
    version = ledger.register_version(SYMBOL, CONTENT)
    assert ledger.register_version(SYMBOL, CONTENT) == version
    assert len(ledger.read()) == 1
    lines = ledger.path.read_text(encoding="utf-8").splitlines()
    record = json.loads(lines[0])
    record["symbol"] = "OTHER"
    ledger.path.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
    with pytest.raises(LedgerConflict):
        ledger.register_version(SYMBOL, CONTENT)


# {
#   "責務": {
#     "test_a_holdout_is_claimed_once_and_only_after_it_ends": "確認期間は終わってから一度だけ使え、二度目は使えない"
#   },
#   "処理": [
#     "期間の終わりの前は使えない", "期間が終わった後に1回使える",
#     "2回目は使えず、登録し直しても使用済みのまま", "使用後は判定の対象の一覧に出ない"
#   ],
#   "戻り値": []
# }
def test_a_holdout_is_claimed_once_and_only_after_it_ends(tmp_path):
    ledger = _ledger(tmp_path)
    version = ledger.register_version(SYMBOL, CONTENT)
    ledger.register_holdout(SYMBOL, version, PERIOD, D0 + 1, D0 + 10)
    with pytest.raises(LedgerError):
        ledger.claim_holdout(SYMBOL, version, PERIOD, D0 + 10)
    assert _data(ledger, state=_state(version)).holdouts[SYMBOL].period == PERIOD
    ledger.claim_holdout(SYMBOL, version, PERIOD, D0 + 11)
    with pytest.raises(HoldoutSpent):
        ledger.claim_holdout(SYMBOL, version, PERIOD, D0 + 12)
    ledger.register_holdout(SYMBOL, version, PERIOD, D0 + 1, D0 + 10)
    with pytest.raises(HoldoutSpent):
        ledger.claim_holdout(SYMBOL, version, PERIOD, D0 + 12)
    assert _data(ledger, state=_state(version)).holdouts == {}


# {
#   "責務": {
#     "test_a_holdout_period_cannot_be_chosen_again": "同じ版に別の確認期間は登録できない(期間の選び直しを防ぐ)"
#   },
#   "処理": ["同じ版に別の期間を登録すると拒否する"],
#   "戻り値": []
# }
def test_a_holdout_period_cannot_be_chosen_again(tmp_path):
    ledger = _ledger(tmp_path)
    version = ledger.register_version(SYMBOL, CONTENT)
    ledger.register_holdout(SYMBOL, version, PERIOD, D0 + 1, D0 + 10)
    with pytest.raises(LedgerConflict):
        ledger.register_holdout(SYMBOL, version, PERIOD, D0 + 1, D0 + 20)
    with pytest.raises(LedgerConflict):
        ledger.register_holdout(SYMBOL, version, "h2", D0 + 1, D0 + 10)


# {
#   "責務": {
#     "test_a_new_version_starts_with_an_unused_holdout": "版を変えると確認期間は未使用から始まり、旧版の期間は使えない"
#   },
#   "処理": [
#     "旧版の期間を使い切る", "新しい版は確認期間が無い扱いになる",
#     "新しい版で同じ期間を登録すると、新しい版の確認期間として未使用になる"
#   ],
#   "戻り値": []
# }
def test_a_new_version_starts_with_an_unused_holdout(tmp_path):
    ledger = _ledger(tmp_path)
    old = ledger.register_version(SYMBOL, CONTENT)
    ledger.register_holdout(SYMBOL, old, PERIOD, D0 + 1, D0 + 10)
    ledger.claim_holdout(SYMBOL, old, PERIOD, D0 + 11)
    new = ledger.register_version(SYMBOL, {**CONTENT, "params": {"n": 6}})
    assert _data(ledger, state=_state(new)).holdouts == {}
    ledger.register_holdout(SYMBOL, new, PERIOD, D0 + 1, D0 + 10)
    assert _data(ledger, state=_state(new)).holdouts[SYMBOL].version == new
    with pytest.raises(LedgerError):
        ledger.claim_holdout(SYMBOL, new, "other", D0 + 11)


# {
#   "責務": {
#     "test_a_broken_ledger_is_missing_and_never_passes": "台帳が壊れていると、読み取りは失敗し、判定では欠損になる"
#   },
#   "処理": [
#     "壊れた行を書く", "読み取りは LedgerBroken になる",
#     "判定の元は例外を出さず、試行と確認期間を無い扱いにする",
#     "壊れた台帳に記録しようとしても、何も書かず失敗する"
#   ],
#   "戻り値": []
# }
def test_a_broken_ledger_is_missing_and_never_passes(tmp_path):
    ledger = _ledger(tmp_path)
    version = ledger.register_version(SYMBOL, CONTENT)
    ledger.register_holdout(SYMBOL, version, PERIOD, D0 + 1, D0 + 10)
    ledger.path.write_text(
        ledger.path.read_text(encoding="utf-8") + "{壊れた行\n", encoding="utf-8"
    )
    with pytest.raises(LedgerBroken):
        ledger.read()
    data = _data(ledger)
    assert data.trials is None and data.var_sr is None and data.holdouts == {}
    with pytest.raises(LedgerError):
        ledger.register_trial("k", version, 0.1)


# {
#   "責務": {
#     "test_a_holdout_of_another_version_fails_c9": "台帳の確認期間が、判定中の版と違えば不合格になる"
#   },
#   "処理": ["判定中の版と違う版の確認期間を渡すと、C9は不合格になる"],
#   "戻り値": []
# }
# {
#   "責務": {
#     "test_c9_uses_only_the_holdout_of_the_fixed_version": "判定中の版と違う版の確認期間は、C9の元に入らない"
#   },
#   "処理": ["別の版で登録した確認期間は、固定した版の判定の元にならない"],
#   "戻り値": []
# }
def test_c9_uses_only_the_holdout_of_the_fixed_version(tmp_path):
    ledger = _ledger(tmp_path)
    other = ledger.register_version(SYMBOL, {**CONTENT, "params": {"n": 9}})
    ledger.register_holdout(SYMBOL, other, PERIOD, D0 + 1, D0 + 60)
    fixed = version_id(CONTENT)
    assert _data(ledger, state=_state(fixed)).holdouts == {}


# {
#   "責務": {
#     "test_the_two_virtual_accounts_are_both_required_for_c7": "C7は2つの仮想口座が両方そろって満たす時だけ合格になる"
#   },
#   "処理": ["片方の口座の取引だけでは、C7は欠損になる"],
#   "戻り値": []
# }
def test_the_two_virtual_accounts_are_both_required_for_c7():
    assert criteria.c7_status({"main": True}) == criteria.MISSING
    assert criteria.c7_status({"main": True, "paper": False}) == criteria.FAIL


# {
#   "責務": {
#     "test_c7_fails_to_pass_with_only_one_virtual_account": "片方の口座の取引だけでは、C7は欠損のまま合格にならない"
#   },
#   "処理": ["主の口座の取引だけを渡すと、C7は欠損になり、判定は合格にならない"],
#   "戻り値": []
# }
def test_c7_fails_to_pass_with_only_one_virtual_account(tmp_path):
    only_main = [item for item in long_data().trades if item.account_id == "main"]
    data = _data(_ledger(tmp_path), only_main, state=_state(VERSION))
    found = evaluate_candidate(
        cfg(order_confirmed=True),
        _state(VERSION),
        SYMBOL,
        ELIGIBLE_NOW,
        data,
        REQUIREMENT,
        None,
        strict=True,
    )
    assert found.criteria["c7_both_accounts"] == criteria.MISSING
    assert found.eligible is False


# {
#   "責務": {
#     "test_c6_method_is_fixed_by_the_version_registration": "C6の手法は版の登録内容で固定され、無ければDSR"
#   },
#   "処理": ["c6_method=spaで版を登録すると、成績の元の手法はspa", "登録に無い版はdsr"],
#   "戻り値": []
# }
def test_c6_method_is_fixed_by_the_version_registration(tmp_path):
    ledger = _ledger(tmp_path)
    spa_content = {**CONTENT, "c6_method": "spa"}
    ledger.register_version(SYMBOL, spa_content)
    assert _data(ledger, state=_state(version_id(spa_content))).c6_methods[SYMBOL] == "spa"
    ledger.register_version(SYMBOL, CONTENT)
    assert _data(ledger).c6_methods[SYMBOL] == "dsr"
    assert _data(None).c6_methods == {}
