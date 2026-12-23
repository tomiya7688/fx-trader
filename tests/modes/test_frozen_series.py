# ruff: noqa: E501  (JSON風コメントは日本語の長い文を含むため、行の長さの検査を外す)
# {
#   "責務": {"test_frozen_series": "版の登録列(歩進検証の日次損益)でのC3、SPA、新しいC7を合成データで確かめる"},
#   "補足": ["実際の価格は読まない。台帳は一時フォルダに作る"]
# }
import json
from dataclasses import replace
from datetime import date

import pytest
from modes_data import (
    D0,
    ELIGIBLE_NOW,
    SYMBOL,
    VERSION,
    at,
    cfg,
    change,
    long_data,
    open_every_day,
    series_days,
    trade,
)

from fx_trader.modes import criteria
from fx_trader.modes.promotion import FrozenSeries, ModeData, evaluate_candidate
from fx_trader.modes.promotion_ledger import (
    LedgerConflict,
    LedgerError,
    PromotionLedger,
    build_mode_data,
    version_id,
)
from fx_trader.modes.state import make_reason, restore

REQUIREMENT = (20, 200)
CONTENT = {"symbol": SYMBOL, "method": "ma", "params": {"n": 5}}
OTHER_CONTENT = {"symbol": SYMBOL, "method": "rsi", "params": {"n": 9}}
TODAY = D0 + 25
MODEL = change(at(D0, 1), "all", "evaluation", make_reason("model", [f"{VERSION}|same"]))


# {
#   "責務": {"_day": "日付の文字を取引日の番号にする"},
#   "処理": ["1970-01-01からの日数を数える"],
#   "引数": {"text": "YYYY-MM-DD"},
#   "戻り値": {"day": "番号"}
# }
def _day(text):
    return (date.fromisoformat(text) - date(1970, 1, 1)).days


# {
#   "責務": {"_rows": "合成の日次の列を作る"},
#   "処理": ["日ごとに円を付ける"],
#   "引数": {"days": "日の一覧", "pnl": "日から円への関数"},
#   "戻り値": {"rows": "(日, 円)の一覧"}
# }
def _rows(days=None, pnl=lambda day: 100.0 + (day % 7) * 10):
    return [(day, pnl(day)) for day in (days if days is not None else series_days())]


# {
#   "責務": {"_ledger": "一時の台帳を作る"},
#   "処理": ["置き場に台帳を指す"],
#   "引数": {"tmp_path": "一時の置き場"},
#   "戻り値": {"ledger": "台帳"}
# }
def _ledger(tmp_path):
    return PromotionLedger(tmp_path / "ledger.jsonl")


# {
#   "責務": {"_registered": "版と日次の列を登録した台帳を作る"},
#   "処理": ["版の登録の後に列を登録する"],
#   "引数": {"tmp_path": "一時の置き場", "rows": "列", "content": "設計の内容"},
#   "戻り値": {"found": "(台帳, 版ID)"}
# }
def _registered(tmp_path, rows=None, content=CONTENT):
    ledger = _ledger(tmp_path)
    version = ledger.register_version(SYMBOL, content)
    ledger.register_series(SYMBOL, version, _rows() if rows is None else rows, TODAY)
    return ledger, version


# {
#   "責務": {"_build": "台帳から成績の元を作る"},
#   "処理": ["固定した版の名前を版IDへ対応させる"],
#   "引数": {"ledger": "台帳", "version": "版ID"},
#   "戻り値": {"data": "成績の元"}
# }
def _build(ledger, version):
    return build_mode_data(
        ledger,
        trades=[],
        pairs=[],
        open_days=open_every_day(),
        state=restore([MODEL]),
        symbols=(SYMBOL,),
        model_ids={VERSION: version},
    )


# {
#   "責務": {"_judge": "昇格の判定を行う"},
#   "処理": ["strictで判定する"],
#   "引数": {"data": "成績の元"},
#   "戻り値": {"candidate": "判定の結果"}
# }
def _judge(data):
    return evaluate_candidate(
        cfg(order_confirmed=True),
        restore([MODEL]),
        SYMBOL,
        ELIGIBLE_NOW,
        data,
        REQUIREMENT,
        None,
        strict=True,
    )


# {
#   "責務": {"test_date_is_the_trading_day_number_and_keeps_its_calendar_year": "日付と取引日の番号の対応を確かめる"},
#   "処理": ["年の境目と保留期間の始めを確かめる"],
#   "引数": [],
#   "戻り値": []
# }
def test_date_is_the_trading_day_number_and_keeps_its_calendar_year():
    assert criteria.day_of_date(date(2026, 11, 30)) == D0
    assert criteria.year_of(criteria.day_of_date(date(2025, 12, 31))) == 2025
    assert criteria.HOLDOUT_FIRST_DAY == _day("2026-08-29")


# {
#   "責務": {"test_c3_needs_three_calendar_years_and_is_missing_below": "暦年が3未満なら欠損になることを確かめる"},
#   "処理": ["2暦年と3暦年の境目を比べる"],
#   "引数": [],
#   "戻り値": []
# }
def test_c3_needs_three_calendar_years_and_is_missing_below():
    two = dict(_rows(series_days(date(2024, 1, 1), date(2025, 12, 31))))
    three = dict(_rows(series_days(date(2023, 12, 31), date(2025, 12, 31))))
    assert criteria.c3_series_status(None)[0] == "missing"
    assert criteria.c3_series_status({})[0] == "missing"
    assert criteria.c3_series_status(two)[0] == "missing"
    # 3暦年になれば判定する。始めの年が1日だけでも、合格の条件は同じ
    assert criteria.c3_series_status(three)[0] == "pass"
    losing_half = {d: (10.0 if d < _day("2024-06-01") else -1.0) for d in series_days()}
    assert criteria.c3_series_status(losing_half)[0] == "fail"


# {
#   "責務": {"test_c3_of_the_promotion_comes_from_the_registered_series_not_the_virtual_trades": "昇格のC3が登録列だけで決まることを確かめる"},
#   "処理": ["列の欠け、版の違い、損失の列を渡す"],
#   "引数": [],
#   "戻り値": []
# }
def test_c3_of_the_promotion_comes_from_the_registered_series_not_the_virtual_trades():
    base = long_data()
    assert _judge(base).criteria["c3_stable"] == "pass"
    assert _judge(replace(base, frozen={})).criteria["c3_stable"] == "missing"
    other = {SYMBOL: replace(base.frozen[SYMBOL], version="v0")}
    assert _judge(replace(base, frozen=other)).criteria["c3_stable"] == "missing"
    bad = {SYMBOL: FrozenSeries(VERSION, dict(_rows(pnl=lambda day: -1.0)))}
    found = _judge(replace(base, frozen=bad))
    assert found.criteria["c3_stable"] == "fail" and found.eligible is False


# {
#   "責務": {"test_c7_needs_only_c1_and_the_second_half_of_each_account_not_three_years": "新しいC7の条件を確かめる"},
#   "処理": ["1年余りの取引で合格し、後半が負なら不合格になる"],
#   "引数": [],
#   "戻り値": []
# }
def test_c7_needs_only_c1_and_the_second_half_of_each_account_not_three_years():
    days = list(range(D0 + 1, D0 + 401))
    # 1日目から400日。暦年の条件(旧C3)は満たせないが、C1と後半の利益は満たす
    runtime = [trade(day, 100 + day % 7) for day in days]
    paper = [replace(trade(day, 90 + day % 7, seq=1), account_id="paper") for day in days]
    data = ModeData(runtime, [], open_every_day(), paper_trades=paper)
    now = at(D0 + 401, 3)
    assert criteria.c3_status(days, {d: 100.0 for d in days}, days[0], days[-1])[0] == "fail"

    def marks(found_data):
        return evaluate_candidate(
            cfg(order_confirmed=True),
            restore([MODEL]),
            SYMBOL,
            now,
            found_data,
            REQUIREMENT,
            None,
            strict=True,
        ).criteria["c7_both_accounts"]

    assert marks(data) == "pass"
    # 全体ではC1が正でも、後半が負の口座があれば不合格
    late_loss = [
        replace(item, pnl=1000.0 + index % 3 if index < 200 else -1.0)
        for index, item in enumerate(paper)
    ]
    assert criteria.c1_status([item.pnl for item in late_loss], 1.96)[0] == "pass"
    assert marks(replace(data, paper_trades=late_loss)) == "fail"


# {
#   "責務": {"test_series_is_written_once_and_cannot_be_overwritten": "列が上書きできないことを確かめる"},
#   "処理": ["同じ内容と違う内容を再登録する"],
#   "引数": {"tmp_path": "一時の置き場"},
#   "戻り値": []
# }
def test_series_is_written_once_and_cannot_be_overwritten(tmp_path):
    ledger, version = _registered(tmp_path)
    size = ledger.path.read_text(encoding="utf-8")
    ledger.register_series(SYMBOL, version, _rows(), TODAY)  # 同じ内容は何も書かない
    with pytest.raises(LedgerConflict):
        ledger.register_series(SYMBOL, version, _rows(pnl=lambda day: 1.0), TODAY)
    assert ledger.path.read_text(encoding="utf-8") == size


# {
#   "責務": {"test_bad_series_is_refused_and_not_written": "不正な列が書かれないことを確かめる"},
#   "処理": ["空、重複、未来、保留期間、不正な値を渡す"],
#   "引数": {"tmp_path": "一時の置き場", "rows": "不正な列"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    "rows",
    [
        [],
        [(_day("2025-01-01"), 1.0), (_day("2025-01-01"), 2.0)],
        [(TODAY, 1.0)],
        [(_day("2026-08-29"), 1.0)],
        [(_day("2025-01-01"), float("nan"))],
        [(_day("2025-01-01"), True)],
        [(1.5, 1.0)],
    ],
)
def test_bad_series_is_refused_and_not_written(tmp_path, rows):
    ledger = _ledger(tmp_path)
    version = ledger.register_version(SYMBOL, CONTENT)
    with pytest.raises(ValueError):
        ledger.register_series(SYMBOL, version, rows, TODAY)
    assert [item["kind"] for item in ledger.read()] == ["version"]


# {
#   "責務": {"test_series_needs_the_registered_version_of_the_symbol_and_ends_before_the_holdout": "版の登録と確認期間の条件を確かめる"},
#   "処理": ["未登録、銘柄違い、重なりを拒否する"],
#   "引数": {"tmp_path": "一時の置き場"},
#   "戻り値": []
# }
def test_series_needs_the_registered_version_of_the_symbol_and_ends_before_the_holdout(tmp_path):
    ledger = _ledger(tmp_path)
    with pytest.raises(LedgerError):
        ledger.register_series(SYMBOL, "0" * 16, _rows(), TODAY)
    version = ledger.register_version(SYMBOL, CONTENT)
    with pytest.raises(LedgerError):
        ledger.register_series("EUR_JPY", version, _rows(), TODAY)
    ledger.register_holdout(SYMBOL, version, "h1", _day("2025-06-01"), _day("2025-07-01"))
    with pytest.raises(LedgerError):
        ledger.register_series(SYMBOL, version, _rows(), TODAY)


# {
#   "責務": {"test_registered_series_reaches_the_judgement_by_the_ledger_version": "登録列が版IDで判定に届くことを確かめる"},
#   "処理": ["別の版には届かない"],
#   "引数": {"tmp_path": "一時の置き場"},
#   "戻り値": []
# }
def test_registered_series_reaches_the_judgement_by_the_ledger_version(tmp_path):
    ledger, version = _registered(tmp_path)
    frozen = _build(ledger, version).frozen[SYMBOL]
    assert frozen.version == VERSION and frozen.daily == dict(_rows())
    assert frozen.others is None
    # 別の版には列が無い
    other = ledger.register_version(SYMBOL, OTHER_CONTENT)
    assert _build(ledger, other).frozen == {}


# {
#   "責務": {"test_a_series_overlapping_a_later_holdout_is_not_used": "後から登録した確認期間と重なる列を使わないことを確かめる"},
#   "処理": ["列の最終日を含む期間を登録する"],
#   "引数": {"tmp_path": "一時の置き場"},
#   "戻り値": []
# }
def test_a_series_overlapping_a_later_holdout_is_not_used(tmp_path):
    ledger, version = _registered(tmp_path)
    ledger.register_holdout(SYMBOL, version, "h1", _day("2025-12-31"), _day("2026-01-31"))
    assert _build(ledger, version).frozen == {}


# {
#   "責務": {"test_a_tampered_series_is_missing_without_breaking_other_criteria": "壊れた列が欠損になることを確かめる"},
#   "処理": ["台帳の列を書き換える"],
#   "引数": {"tmp_path": "一時の置き場", "days": "壊した中身"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    "days",
    [
        [[_day("2025-01-02"), 1.0], [_day("2025-01-01"), 1.0]],
        [[_day("2026-09-01"), 1.0]],
        [[_day("2025-01-01"), "1"]],
        "broken",
    ],
)
def test_a_tampered_series_is_missing_without_breaking_other_criteria(tmp_path, days):
    ledger, version = _registered(tmp_path)
    lines = ledger.path.read_text(encoding="utf-8").splitlines()
    record = json.loads(lines[-1])
    record["days"] = days
    ledger.path.write_text("\n".join([*lines[:-1], json.dumps(record)]) + "\n", encoding="utf-8")
    data = _build(ledger, version)
    assert data.frozen == {} and data.c6_methods == {SYMBOL: "dsr"}


# {
#   "責務": {"test_a_broken_ledger_leaves_no_series": "壊れた台帳では列が無いことを確かめる"},
#   "処理": ["壊れた行を足す"],
#   "引数": {"tmp_path": "一時の置き場"},
#   "戻り値": []
# }
def test_a_broken_ledger_leaves_no_series(tmp_path):
    ledger, version = _registered(tmp_path)
    with ledger.path.open("a", encoding="utf-8") as handle:
        handle.write("{broken\n")
    assert _build(ledger, version).frozen == {}


# {
#   "責務": {"test_spa_uses_the_series_of_every_other_trial_version_on_the_same_days": "SPAの比べる系列が揃う条件を確かめる"},
#   "処理": ["列の欠けと日の違いでは欠損にする"],
#   "引数": {"tmp_path": "一時の置き場"},
#   "戻り値": []
# }
def test_spa_uses_the_series_of_every_other_trial_version_on_the_same_days(tmp_path):
    ledger, version = _registered(tmp_path)
    other = ledger.register_version(SYMBOL, OTHER_CONTENT)
    ledger.register_trial("a", version, 0.5)
    ledger.register_trial("b", other, 0.1)
    # 他の版の列が無ければ、試行を落とさず欠損にする
    assert _build(ledger, version).frozen[SYMBOL].others is None
    ledger.register_series(SYMBOL, other, _rows(pnl=lambda day: -1.0), TODAY)
    others = _build(ledger, version).frozen[SYMBOL].others
    assert others == (tuple(-1.0 for _ in series_days()),)
    third = ledger.register_version(SYMBOL, {**OTHER_CONTENT, "params": {"n": 2}})
    ledger.register_trial("c", third, 0.1)
    ledger.register_series(SYMBOL, third, _rows(series_days()[1:]), TODAY)
    assert _build(ledger, version).frozen[SYMBOL].others is None


# {
#   "責務": {"test_version_id_is_not_changed_by_registering_a_series": "列の登録で版IDが変わらないことを確かめる"},
#   "処理": ["版IDを内容から作り直す"],
#   "引数": {"tmp_path": "一時の置き場"},
#   "戻り値": []
# }
def test_version_id_is_not_changed_by_registering_a_series(tmp_path):
    _, version = _registered(tmp_path)
    assert version == version_id(CONTENT)
