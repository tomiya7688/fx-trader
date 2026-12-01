# {
#   "責務": {
#     "test_promotion": "新しい組み合わせを、候補の口座で比べてから入れ替えることを確かめる"
#   }
# }
from datetime import UTC, datetime
from decimal import Decimal

import numpy as np
import pytest
from paper_data import (
    DAY_MS,
    REAL_CONFIG,
    T0,
    FixedRates,
    at,
    bar_at,
    flat_series,
    make_config,
    signal,
    table,
)
from paper_models import portfolio_record, save_trial_at, train_bundle
from test_runner import START, Market, query, run

from fx_trader.config import ConfigError
from fx_trader.paper import runner
from fx_trader.paper.account import (
    CANDIDATE,
    JUDGE,
    RESEARCH,
    AccountSpec,
    PaperAccount,
    account_specs,
)
from fx_trader.paper.signals import JudgeChoice, judge_portfolio
from fx_trader.paper.store import AccountState, PaperStore
from fx_trader.predict import registry
from fx_trader.predict.config import load_predict_config
from fx_trader.predict.portfolio import Options
from fx_trader.predict.sessions import trading_day
from fx_trader.storage import Store

CONFIG = make_config()
# 取引日の番号。どの値でも同じに動く
B = 20_000
# 日の損失の上限(円)。最悪の日はこの負の値まで許す
LIMIT = Decimal(str(CONFIG.portfolio.budget_yen * CONFIG.portfolio.daily_loss_share))
# 候補が判定の口座に勝つ、1日あたりの損益
WIN, BASE = Decimal(100), Decimal(10)


# {
#   "責務": {"trial": "採用された組み合わせの試行を作る"},
#   "処理": ["指定の取引日の始めの3時間前に記録したことにする"],
#   "引数": {"number": "試行の番号", "day": "使えるようになる取引日", "changes": "置き換える項目"},
#   "戻り値": {"trial": "試行"}
# }
def trial(number, day, **changes):
    logged = datetime.fromtimestamp((day * DAY_MS - 5 * 3_600_000) / 1000, UTC)
    values = {
        "id": number,
        "logged_at": logged.isoformat(timespec="seconds"),
        "kind": "portfolio",
        "status": "ok",
        "adopted": True,
        "chosen": [],
    }
    return values | changes


# {
#   "責務": {"record": "日の記録の1行を作る"},
#   "処理": ["口座、取引日、状態、損益をまとめる"],
#   "引数": {"account": "口座", "day": "取引日", "status": "状態", "pnl": "日の損益(円)"},
#   "戻り値": {"row": "日の記録"}
# }
def record(account, day, status="ok", pnl=0):
    return {"account": account, "day": day, "status": status, "pnl_yen": Decimal(str(pnl))}


# {
#   "責務": {"start": "候補の口座の記録が始まった1日目の記録を作る"},
#   "処理": ["判定の口座はok、候補の口座はno_candidateにする"],
#   "引数": {"day": "取引日"},
#   "戻り値": {"rows": "日の記録"}
# }
def start(day=B):
    return [record(JUDGE, day), record(CANDIDATE, day, "no_candidate")]


# {
#   "責務": {"paired": "判定と候補の口座の、続く日の記録を作る"},
#   "処理": ["指定の日から、日ごとに2つの口座の行を作る"],
#   "引数": {
#     "first": "最初の取引日", "judge": "判定の口座の(状態, 損益)の一覧",
#     "candidate": "候補の口座の(状態, 損益)の一覧"
#   },
#   "戻り値": {"rows": "日の記録"}
# }
def paired(first, judge, candidate):
    rows = []
    for offset, (left, right) in enumerate(zip(judge, candidate, strict=True)):
        rows.append(record(JUDGE, first + offset, *left))
        rows.append(record(CANDIDATE, first + offset, *right))
    return rows


# {
#   "責務": {"winning": "候補が3条件を満たす日の記録を作る"},
#   "処理": ["B+1から指定の日数、両方の口座をokにする"],
#   "引数": {"days": "日数", "first": "最初の取引日"},
#   "戻り値": {"rows": "日の記録"}
# }
def winning(days, first=B + 1):
    return paired(first, [("ok", BASE)] * days, [("ok", WIN)] * days)


# {
#   "責務": {"ids": "選んだ結果の、今と候補の試行の番号を返す"},
#   "処理": ["Noneはそのままにする"],
#   "引数": {"choice": "JudgeChoice"},
#   "戻り値": ["今の番号", "候補の番号"]
# }
def ids(choice):
    assert isinstance(choice, JudgeChoice)
    pick = (choice.incumbent, choice.candidate)
    return tuple(None if item is None else item["id"] for item in pick)


# {
#   "責務": {
#     "test_first_portfolio_goes_to_judge": "最初の組み合わせは候補にならないことを確認する"
#   },
#   "処理": [
#     "候補の口座の記録がない時は、最新の採用をそのまま判定の口座に使う",
#     "記録が始まった後に、最初の採用が届いた場合も判定の口座に使う"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_first_portfolio_goes_to_judge():
    assert ids(judge_portfolio([trial(1, B)], [], B, CONFIG)) == (1, None)
    assert ids(judge_portfolio([], [], B, CONFIG)) == (None, None)
    rows = [record(JUDGE, B, "no_portfolio"), record(CANDIDATE, B, "no_candidate")]
    choice = judge_portfolio([trial(1, B + 1)], rows, B + 1, CONFIG)
    assert ids(choice) == (1, None)
    assert choice.switches == ()


# {
#   "責務": {
#     "test_old_records_keep_latest_portfolio":
#       "候補の口座の記録がない今の記録では、今と同じ組み合わせを使うことを確認する"
#   },
#   "処理": ["判定の口座の記録だけがある時に、日ごとに最新の採用を返すか調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_old_records_keep_latest_portfolio():
    trials = [trial(1, B - 5), trial(2, B - 2), trial(3, B)]
    rows = [record(JUDGE, day) for day in range(B - 5, B)]
    for day, expected in ((B - 5, 1), (B - 3, 1), (B - 2, 2), (B, 3)):
        assert ids(judge_portfolio(trials, rows, day, CONFIG)) == (expected, None)


# {
#   "責務": {
#     "test_new_portfolio_waits_as_candidate": "次の組み合わせは判定の口座に入らないことを確認する"
#   },
#   "処理": ["記録が始まった後に届いた採用が、候補になり、判定の口座は前のままか調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_new_portfolio_waits_as_candidate():
    trials = [trial(1, B), trial(2, B + 1)]
    assert ids(judge_portfolio(trials, start(), B + 1, CONFIG)) == (1, 2)
    rows = start() + winning(4)
    assert ids(judge_portfolio(trials, rows, B + 5, CONFIG)) == (1, 2)


# {
#   "責務": {
#     "test_promotion_after_min_days": "3条件を満たすと10日目の後に入れ替わることを確認する"
#   },
#   "処理": ["9日では入れ替わらず、10日目の記録の次の取引日から候補を使うか調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_promotion_after_min_days():
    trials = [trial(1, B), trial(2, B + 1)]
    rows = start() + winning(10)
    assert ids(judge_portfolio(trials, start() + winning(9), B + 10, CONFIG)) == (1, 2)
    # 10日目の記録がまだない日の途中は、前のまま
    assert ids(judge_portfolio(trials, rows, B + 10, CONFIG)) == (1, 2)
    choice = judge_portfolio(trials, rows, B + 11, CONFIG)
    assert ids(choice) == (2, None)
    assert choice.switches == ((B + 11, 1, 2),)


# {
#   "責務": {
#     "test_promotion_boundaries": "3条件の各1つだけが足りない場合と、ちょうどの場合を確認する"
#   },
#   "処理": ["候補の損益を変えて、入れ替わるかを調べる"],
#   "引数": {
#     "judge": "判定の口座の日の損益",
#     "candidate": "候補の口座の日の損益",
#     "promoted": "入れ替わるか"
#   },
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("judge", "candidate", "promoted"),
    [
        # 合計が0は正でない
        ([BASE] * 10, [Decimal(0)] * 10, False),
        ([Decimal(-5)] * 10, [Decimal(1)] * 9 + [Decimal(-9)], False),
        # 同額は、今の口座より大きくない
        ([BASE] * 10, [BASE] * 10, False),
        ([BASE] * 10, [BASE] * 9 + [BASE + Decimal("0.01")], True),
        # 最悪の日が上限ちょうどは許し、1銭でも超えたら落とす
        ([BASE] * 10, [LIMIT + 1000] * 9 + [-LIMIT], True),
        ([BASE] * 10, [LIMIT + 1000] * 9 + [-LIMIT - Decimal("0.01")], False),
    ],
)
def test_promotion_boundaries(judge, candidate, promoted):
    trials = [trial(1, B), trial(2, B + 1)]
    rows = start() + paired(B + 1, [("ok", v) for v in judge], [("ok", v) for v in candidate])
    expected = (2, None) if promoted else (1, None)
    assert ids(judge_portfolio(trials, rows, B + 11, CONFIG)) == expected


# {
#   "責務": {
#     "test_only_days_ok_in_both_are_counted": "両方の口座がokの日だけを数えることを確認する"
#   },
#   "処理": [
#     "片方がokでない日を混ぜて、10日がそろう日まで判定しないか調べる",
#     "そろわない日の損益は比べる合計に入れない"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_only_days_ok_in_both_are_counted():
    trials = [trial(1, B), trial(2, B + 1)]
    judge = [("ok", BASE)] * 5 + [("no_price", 0), ("ok", BASE)] + [("ok", BASE)] * 5
    candidate = [("ok", WIN)] * 5 + [("ok", -LIMIT * 5), ("market_closed", 0)] + [("ok", WIN)] * 5
    rows = start() + paired(B + 1, judge, candidate)
    # 両方がokの日は、12日のうち10日。12日目の記録の後に入れ替わる
    assert ids(judge_portfolio(trials, rows[:-2], B + 12, CONFIG)) == (1, 2)
    assert ids(judge_portfolio(trials, rows, B + 13, CONFIG)) == (2, None)


# {
#   "責務": {
#     "test_rejected_candidate_not_retried": "落とした候補を、もう一度候補にしないことを確認する"
#   },
#   "処理": [
#     "不合格の候補は落とし、新しい試行が届くまで候補なしにする",
#     "記録のある20取引日で10日がそろわない候補を落とす。20日目に10日目がそろえば判定する"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_rejected_candidate_not_retried():
    trials = [trial(1, B), trial(2, B + 1)]
    losing = start() + paired(B + 1, [("ok", BASE)] * 10, [("ok", -1)] * 10)
    later = losing + paired(B + 11, [("ok", 0)] * 10, [("no_candidate", 0)] * 10)
    assert ids(judge_portfolio(trials, later, B + 21, CONFIG)) == (1, None)
    newer = [*trials, trial(3, B + 15)]
    assert ids(judge_portfolio(newer, later, B + 21, CONFIG)) == (1, 3)

    # 20日のうち両方がokの日が9日なら、20日目の記録の後に落とす
    judge = [("ok", BASE)] * 20
    nine = [("ok", WIN)] * 9 + [("no_price", 0)] * 11
    rows = start() + paired(B + 1, judge, nine)
    assert ids(judge_portfolio(trials, rows[:-2], B + 20, CONFIG)) == (1, 2)
    assert ids(judge_portfolio(trials, rows, B + 21, CONFIG)) == (1, None)
    # 記録のない日(停止していた日)は20日に数えない
    gap = start() + paired(B + 1, judge[:10], nine[:10]) + paired(B + 15, judge[10:], nine[10:])
    assert ids(judge_portfolio(trials, gap[:-2], B + 24, CONFIG)) == (1, 2)
    assert ids(judge_portfolio(trials, gap, B + 25, CONFIG)) == (1, None)
    # 20日目にちょうど10日目がそろえば、落とさずに判定する
    ten = [("no_price", 0)] * 10 + [("ok", WIN)] * 10
    rows = start() + paired(B + 1, judge, ten)
    assert ids(judge_portfolio(trials, rows, B + 21, CONFIG)) == (2, None)


# {
#   "責務": {
#     "test_candidate_pinned_until_decision": "判定の前の新しい試行で、候補が替わらないか確認する"
#   },
#   "処理": [
#     "候補を比べている間に届いた試行を、判定まで候補にしない",
#     "判定の後は、より新しい試行のうち最新を次の候補にする"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_candidate_pinned_until_decision():
    trials = [trial(1, B), trial(2, B + 1), trial(3, B + 3), trial(4, B + 4)]
    assert ids(judge_portfolio(trials, start() + winning(5), B + 6, CONFIG)) == (1, 2)
    choice = judge_portfolio(trials, start() + winning(10), B + 11, CONFIG)
    assert ids(choice) == (2, 4)
    losing = start() + paired(B + 1, [("ok", BASE)] * 10, [("ok", -1)] * 10)
    assert ids(judge_portfolio(trials, losing, B + 11, CONFIG)) == (1, 4)


# {
#   "責務": {
#     "test_incumbent_without_model_is_replaced":
#       "版のない日が続く組み合わせの入れ替えを確認する"
#   },
#   "処理": ["版がない日の数と、候補の日の状態を変えて、選び方を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_incumbent_without_model_is_replaced():
    trials = [trial(1, B), trial(2, B + 1)]
    broken = [("no_model", 0)] * 2
    # 1日だけでは替えない
    rows = start() + paired(B + 1, broken[:1], [("ok", WIN)])
    assert ids(judge_portfolio(trials, rows, B + 2, CONFIG)) == (1, 2)
    # 版がない日が2日続き、候補が動いた場合は、次の取引日から候補を使う
    rows = start() + paired(B + 1, broken, [("ok", WIN)] * 2)
    choice = judge_portfolio(trials, rows, B + 3, CONFIG)
    assert ids(choice) == (2, None)
    assert choice.switches == ((B + 3, 1, 2),)
    # 版がある日をはさめば、数え直す
    judge = [("no_model", 0), ("ok", BASE), ("no_model", 0)]
    rows = start() + paired(B + 1, judge, [("ok", WIN)] * 3)
    assert ids(judge_portfolio(trials, rows, B + 4, CONFIG)) == (1, 2)
    # 候補が動かない日は残し、動いた日の次の取引日から使う
    candidate = [("ok", WIN), ("market_closed", 0), ("ok", WIN)]
    rows = start() + paired(B + 1, [("no_model", 0)] * 3, candidate)
    assert ids(judge_portfolio(trials, rows, B + 3, CONFIG)) == (1, 2)
    assert judge_portfolio(trials, rows, B + 4, CONFIG).switches == ((B + 4, 1, 2),)


# {
#   "責務": {
#     "test_candidate_without_model_gives_way_to_newer_one":
#       "版のない候補を落とすことを確認する"
#   },
#   "処理": ["判定と候補の両方に版がない記録で、届いた次の組み合わせを調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_candidate_without_model_gives_way_to_newer_one():
    trials = [trial(1, B), trial(2, B + 1)]
    broken = [("no_model", 0)] * 2
    rows = start() + paired(B + 1, broken, broken)
    # 両方に版がなければ候補を落とし、届いた次の組み合わせを比べずに使う
    assert ids(judge_portfolio(trials, rows, B + 3, CONFIG)) == (1, None)
    choice = judge_portfolio([*trials, trial(3, B + 3)], rows, B + 3, CONFIG)
    assert ids(choice) == (3, None)
    assert choice.switches == ((B + 3, 1, 3),)


# {
#   "責務": {
#     "test_portfolio_with_venue_outside_paper_is_unsupported":
#       "扱わない取得元の組み合わせを除くことを確認する"
#   },
#   "処理": ["株式の行を足した組み合わせが、候補にならないか調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_portfolio_with_venue_outside_paper_is_unsupported():
    good = portfolio_record([("a", "gmo_fx", "USD_JPY")])["chosen"]
    mixed = portfolio_record([("a", "gmo_fx", "USD_JPY"), ("b", "yahoo", "SPY")])["chosen"]
    trials = [trial(1, B, chosen=good), trial(2, B + 1, chosen=mixed)]
    assert ids(judge_portfolio(trials, start(), B + 1, CONFIG)) == (1, None)


# {
#   "責務": {
#     "test_unsupported_incumbent_is_replaced_at_once":
#       "今の組み合わせが対応していない場合は、候補をすぐに使うことを確認する"
#   },
#   "処理": [
#     "対応していない今の組み合わせを、届いた試行ですぐに入れ替える",
#     "対応していない試行は候補にしない"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_unsupported_incumbent_is_replaced_at_once():
    bad = {"chosen": [{"version": "v", "unknown": 1}]}
    trials = [trial(1, B, **bad), trial(2, B + 1)]
    choice = judge_portfolio(trials, start(), B + 1, CONFIG)
    assert ids(choice) == (2, None)
    assert choice.switches == ((B + 1, 1, 2),)
    # 対応していない試行は候補にせず、次の試行を待つ
    trials = [trial(1, B), trial(2, B + 1, **bad)]
    assert ids(judge_portfolio(trials, start(), B + 1, CONFIG)) == (1, None)
    trials.append(trial(3, B + 2))
    assert ids(judge_portfolio(trials, start(), B + 2, CONFIG)) == (1, 3)


# {
#   "責務": {
#     "test_choice_uses_only_earlier_information":
#       "当日以降の記録と、日の始めの後の試行を使わないことを確認する"
#   },
#   "処理": ["当日以降の記録と、日の途中の試行を足しても、同じ結果になるか調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_choice_uses_only_earlier_information():
    trials = [trial(1, B), trial(2, B + 1)]
    rows = start() + winning(10)
    expected = judge_portfolio(trials, rows[:-2], B + 10, CONFIG)
    # 日の途中に記録した試行。日の始めより後
    noon = datetime.fromtimestamp(((B + 10) * DAY_MS + 3_600_000) / 1000, UTC)
    late = trial(3, B + 10) | {"logged_at": noon.isoformat(timespec="seconds")}
    assert judge_portfolio([*trials, late], rows, B + 10, CONFIG) == expected
    # 並びの順は結果を変えない
    assert judge_portfolio(trials[::-1], rows[::-1], B + 10, CONFIG) == expected


# {
#   "責務": {"test_promotion_days_are_configured": "比べる日数の設定と、その検査を確認する"},
#   "処理": ["既定の10日と20日を読み、下限が上限より大きい設定を拒否する"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_promotion_days_are_configured(tmp_path):
    assert (CONFIG.portfolio.promotion_min_days, CONFIG.portfolio.promotion_max_days) == (10, 20)
    source = REAL_CONFIG.read_text(encoding="utf-8")
    for old, new in (
        ("promotion_min_days = 10", "promotion_min_days = 21"),
        ("promotion_max_days = 20", "promotion_max_days = 0"),
        ("promotion_min_days = 10", "promotion_min_days = 1.5"),
    ):
        path = tmp_path / "predict.toml"
        path.write_text(source.replace(old, new), encoding="utf-8")
        with pytest.raises(ConfigError):
            load_predict_config(path)
    # 短い設定では、その日数で判定する
    short = make_config(promotion_min_days=2, promotion_max_days=3)
    rows = start() + winning(2)
    trials = [trial(1, B), trial(2, B + 1)]
    assert ids(judge_portfolio(trials, rows, B + 3, short)) == (2, None)


# {
#   "責務": {
#     "test_candidate_account_rules_match_judge": "倍率とquote_tailの扱いが判定の口座と同じか見る"
#   },
#   "処理": [
#     "候補の口座は判定の口座と同じ予算で、倍率がない",
#     "研究の口座の倍率を上げても、候補の口座の数量は判定の口座と同じ",
#     "気配の足を含む合図を、判定の口座と同じく拒否する"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_candidate_account_rules_match_judge():
    config = make_config(research_leverage={"fx": 4.0, "crypto_margin": 2.0, "crypto_spot": 1.0})
    specs = {spec.name: spec for spec in account_specs(config, [("gmo_fx", "USD_JPY")])}
    assert [name for name in specs][:3] == [JUDGE, RESEARCH, CANDIDATE]
    judge, candidate = specs[JUDGE], specs[CANDIDATE]
    assert (candidate.budget_yen, candidate.leverage, candidate.symbols) == (
        judge.budget_yen,
        judge.leverage,
        judge.symbols,
    )
    options = Options("market", 0.0, (), 0.02)
    pred_ms = at(0, 10)
    orders = {}
    for name in (JUDGE, CANDIDATE, RESEARCH):
        account = PaperAccount(specs[name], config, AccountState())
        rows = account.on_signals([(signal(pred_ms), options)], FixedRates())
        orders[name] = table(rows, "orders")[0]
        tail = PaperAccount(specs[name], config, AccountState())
        rows = tail.on_signals([(signal(pred_ms, quote_tail=True), options)], FixedRates())
        reasons = [row.get("reason") for row in table(rows, "order_events")]
        assert ("quote_tail" in reasons) == (name != RESEARCH)
    assert orders[CANDIDATE]["quantity"] == orders[JUDGE]["quantity"]
    assert orders[RESEARCH]["quantity"] > orders[JUDGE]["quantity"]


# {
#   "責務": {
#     "test_open_position_keeps_its_conditions": "入れ替えの後も建てた時の条件で決済するか見る"
#   },
#   "処理": [
#     "利益確定ありの条件で建てた後に、利益確定なしの条件の合図を受ける",
#     "価格が上がった時に、建てた時の利益確定で決済されるか調べる"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_open_position_keeps_its_conditions():
    account = PaperAccount(AccountSpec(JUDGE, Decimal(100000), {}, None), CONFIG, AccountState())
    first = at(0, 10)
    series = flat_series(first - 60_000, 80, moves={first + 20 * 60_000: 1.0})
    old = Options("market", 1.5, (), 0.02)
    new = Options("market", 0.0, (), 0.02)
    rows = account.on_signals([(signal(first, horizon_min=60), old)], FixedRates())
    for position in range(1, len(series.ts_ms)):
        bar = bar_at(series, position)
        rows += account.on_bar("gmo_fx:USD_JPY", bar, FixedRates())
        if bar.ts_ms == first + 5 * 60_000:
            # 入れ替えの後の条件の合図。同じ銘柄の建玉があるので建てない
            later = signal(bar.ts_ms + 60_000, horizon_min=60)
            rows += account.on_signals([(later, new)], FixedRates())
    (trade,) = table(rows, "trades")
    assert trade["reason"] == "take_profit"


# {
#   "責務": {"test_restart_same_choice": "日の途中の再起動で、同じ組み合わせになることを確認する"},
#   "処理": [
#     "1日目の途中に、次の採用を記録する",
#     "続けて動かした場合と、2日目の途中で再起動した場合の、2日目の版の一覧と注文を比べる",
#     "2日目は、判定の口座が前の組み合わせ、候補の口座が次の組み合わせを使うか調べる"
#   ],
#   "引数": {"tmp_path": "一時フォルダ", "monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_restart_same_choice(tmp_path, monkeypatch):
    # 合成の価格でも建てるように、見込みの向きだけで建てる(test_runnerと同じ)
    monkeypatch.setattr(
        registry,
        "decide",
        lambda decision, up, size, change, cost: np.where(up >= 0.5, 1, -1).astype(np.int8),
    )
    env = Market(tmp_path, train_bundle())
    later = portfolio_record(env.versions)
    base = {"entry": "market", "take_profit_atr": 0.0}
    later["chosen"] = [row | base for row in later["chosen"]]
    with Store(env.db) as store:
        # 1日目の途中に記録した、次の採用
        save_trial_at(store, env.db, later, T0 + 3_600_000)
    end = at(1, 8)
    plain = run(env, START, end)
    day = int(trading_day(end))
    plan = plain.plans[day]
    first = {item.options for item in plan.accounts[JUDGE]}
    second = {item.options for item in plan.accounts[CANDIDATE]}
    assert {option.take_profit_atr for option in first} == {1.5}
    assert {option.take_profit_atr for option in second} == {0.0}
    assert plan.accounts[RESEARCH] == plan.accounts[JUDGE]
    rows = query(env.paper, "SELECT account, status FROM daily WHERE day=?", (day - 1,))
    assert {row["account"]: row["status"] for row in rows}[CANDIDATE] == "no_candidate"
    sql = "SELECT account, version, pred_ms, kind FROM orders ORDER BY 1, 2, 3, 4"
    orders = query(env.paper, sql)
    assert {row["account"] for row in orders} >= {JUDGE, CANDIDATE}

    env.paper = tmp_path / "restarted.sqlite"
    middle = at(1, 7, 30)
    run(env, START, middle)
    restarted = run(env, middle + 5_000, end)
    assert restarted.plans[day] == plan
    assert query(env.paper, sql) == orders


# {
#   "責務": {"part_row": "版の建玉ごとの損益の内訳を持つ、日の記録の1行を作る"},
#   "処理": ["内訳の合計を口座全体の損益にする"],
#   "引数": {"account": "口座", "day": "取引日", "parts": "(版, 予測の時刻)と損益の対応"},
#   "戻り値": {"row": "日の記録"}
# }
def part_row(account, day, parts):
    values = {key: Decimal(str(value)) for key, value in parts.items()}
    total = sum(values.values(), Decimal(0))
    return {"account": account, "day": day, "status": "ok", "pnl_yen": total, "parts": values}


# {
#   "責務": {"chosen": "版の名前から、対応している組み合わせの行を作る"},
#   "処理": ["試行の記録の形の行を作る"],
#   "引数": {"versions": "版の名前"},
#   "戻り値": {"rows": "chosenの行"}
# }
def chosen(*versions):
    return portfolio_record([(version, "gmo_fx", "USD_JPY") for version in versions])["chosen"]


# {
#   "責務": {"opened": "取引日の始めの予測の時刻を返す"},
#   "処理": ["日本時間7時の時刻にする"],
#   "引数": {"day": "取引日"},
#   "戻り値": {"pred_ms": "予測の時刻"}
# }
def opened(day):
    return day * DAY_MS - 2 * 3_600_000


# {
#   "責務": {
#     "test_previous_positions_not_compared":
#       "前の候補と前の組み合わせの建玉の損益を、次の比べる日に入れないことを確認する"
#   },
#   "処理": [
#     "落とした候補の版の大きい損の建玉を、次の候補の比べる日に入れる",
#     "同じ版でも、候補が始まる前に建てた建玉は数えない",
#     "判定の口座も、今の組み合わせの版と、使い始めた後の建玉だけで比べる"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_previous_positions_not_compared():
    first = {"chosen": chosen("v1")}
    second = {"chosen": chosen("v2")}
    third = {"chosen": chosen("v2", "v3")}
    trials = [trial(1, B, **first), trial(2, B + 1, **second), trial(3, B + 11, **third)]
    # 2は10日で負けて落ちる
    rows = start() + paired(B + 1, [("ok", BASE)] * 10, [("ok", -1)] * 10)
    for offset in range(10):
        day = B + 11 + offset
        # 候補の口座: 前の候補の版v2の建玉(2の期間に建てた)の大きい損と、3の建玉の勝ち
        old = {("v2", opened(B + 5)): -LIMIT * 2} if offset == 0 else {}
        rows.append(part_row(CANDIDATE, day, old | {("v3", opened(day)): WIN}))
        rows.append(part_row(JUDGE, day, {("v1", opened(day)): BASE}))
    choice = judge_portfolio(trials, rows, B + 21, CONFIG)
    assert ids(choice) == (3, None)
    # 判定の口座: 入れ替えの前の組み合わせの版v1の建玉の勝ちは、次の比べる日に入れない
    trials.append(trial(4, B + 21, chosen=chosen("v4")))
    later = []
    for offset in range(10):
        day = B + 21 + offset
        before = {("v1", opened(B + 20)): 50_000} if offset == 0 else {}
        later.append(part_row(JUDGE, day, before | {("v3", opened(day)): BASE}))
        later.append(part_row(CANDIDATE, day, {("v4", opened(day)): WIN}))
    assert ids(judge_portfolio(trials, rows + later, B + 31, CONFIG)) == (4, None)


# {
#   "責務": {
#     "test_late_settlement_is_counted_on_an_open_day":
#       "締めた後の決済を、常駐を続けた場合、再起動した場合、分析で同じ日の損益にすることを確認する"
#   },
#   "処理": [
#     "1日後の建玉を持ったまま、足が遅れた銘柄の取引日を締める",
#     "締めた日の時刻の足で損切りに届く決済を、締めた日の次の日に数える",
#     "記録に書き、メモリの日の記録、読み直した日の記録、day_pnls、組み立て直した口座を比べる"
#   ],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_late_settlement_is_counted_on_an_open_day(tmp_path):
    pred_ms = at(0, 9)
    first = int(trading_day(pred_ms))
    late = at(1, 5)
    series = flat_series(pred_ms, (at(1, 6) - pred_ms) // 60_000, moves={late + 600_000: -10.0})
    spec = account_specs(CONFIG, [])[0]
    account = PaperAccount(spec, CONFIG, AccountState())
    options = Options("market", 0.0, (), 0.02)
    item = signal(pred_ms, horizon_min=11440, version="day", stop_width=5.0)
    history, minutes = [], []
    rows = account.on_signals([(item, options)], FixedRates())
    stop = int((late - pred_ms) // 60_000)
    for position in range(1, stop):
        rows += account.on_bar("gmo_fx:USD_JPY", bar_at(series, position), FixedRates())
    # 足が遅れた銘柄の建玉を持ったまま、1日目を締める
    closing = account.mark_day(first, FixedRates())
    history.append(runner._closed_row(account, first, "ok", closing))
    closing += account.end_day(first)
    minutes.append(rows + closing)
    # 締めた日の時刻の足が後から届き、損切りで決済する
    rows = []
    for position in range(stop, len(series.ts_ms)):
        rows += account.on_bar("gmo_fx:USD_JPY", bar_at(series, position), FixedRates())
    (trade,) = table(rows, "trades")
    assert int(trading_day(trade["exit_ms"])) == first
    assert trade["exit_day"] == first + 1
    closing = account.mark_day(first + 1, FixedRates())
    history.append(runner._closed_row(account, first + 1, "ok", closing))
    minutes.append(rows + closing + account.end_day(first + 1))
    with PaperStore(tmp_path / "paper.sqlite") as paper:
        run_id = paper.start_run(0, "test", {})
        for made in minutes:
            paper.append(run_id, made)
        pnls = paper.day_pnls(JUDGE, first, first + 1)
        loaded = runner._load_history(paper)
        restored = PaperAccount(spec, CONFIG, paper.open_state(JUDGE))
    assert [pnls.get(day, Decimal(0)) for day in (first, first + 1)] == [
        row["pnl_yen"] for row in history
    ]
    assert restored.closed_pnl(first + 1) == account.closed_pnl(first + 1)
    assert loaded == history
    trials = [trial(1, first)]
    expected = judge_portfolio(trials, history, first + 2, CONFIG)
    assert judge_portfolio(trials, loaded, first + 2, CONFIG) == expected
