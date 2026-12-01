import csv
import json
import re
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from decimal import Decimal

import pytest
from paper_data import DAY_MS, T0, at, make_config
from paper_models import portfolio_record
from test_store import DEFAULT_TOML

from fx_trader.cli import main
from fx_trader.models import MINUTE_MS, Bar
from fx_trader.paper.analysis import (
    CONFIDENCE_EDGES,
    accuracy_rows,
    judge_evidence,
    prediction_outcomes,
    symbol_day_rows,
    trade_rows,
    write_analysis,
)
from fx_trader.paper.runner import _load_history, write_daily_report
from fx_trader.paper.signals import judge_portfolio
from fx_trader.paper.store import PaperStore, Row, day_text
from fx_trader.storage import Store

# T0の取引日の番号
FIRST = (T0 + 2 * 3_600_000) // DAY_MS


# {
#   "責務": {"stores": "一時の仮想取引の記録と価格の保存先を開く"},
#   "処理": ["2つの保存先を作って渡し、閉じる"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": ["仮想取引の記録", "価格の保存先"]
# }
@pytest.fixture
def stores(tmp_path):
    with PaperStore(tmp_path / "paper.sqlite") as paper, Store(tmp_path / "fx.sqlite3") as market:
        yield paper, market


# {
#   "責務": {"append": "新しい実行として、行を追記する"},
#   "処理": ["実行を始めて追記する"],
#   "引数": {"paper": "仮想取引の記録", "rows": "行"},
#   "戻り値": []
# }
def append(paper, rows):
    paper.append(paper.start_run(1, "0.1.0", {}), rows)


# {
#   "責務": {"prediction": "予測の行を作る"},
#   "処理": ["15分の買いの予測に、指定の値を足す"],
#   "引数": {"pred_ms": "予測の時刻", "changes": "置き換える項目"},
#   "戻り値": {"row": "predictionsの行"}
# }
def prediction(pred_ms, **changes):
    values = {
        "version": "v1",
        "pred_ms": pred_ms,
        "source": "gmo_fx",
        "symbol": "USD_JPY",
        "horizon_min": 15,
        "direction": 1,
        "confidence": 0.6,
        "ev": 0.4,
        "cost": 0.1,
        "entry": 1,
        "status": "ok",
        "quote_tail": 0,
    }
    return Row("predictions", values | changes)


# {
#   "責務": {"quote": "1分の買値と売値の足を作る"},
#   "処理": ["中値の前後に、差の半分を置いた足にする"],
#   "引数": {
#     "start_ms": "足の開始", "mid": "中値の文字列", "spread": "差の文字列",
#     "source": "取得元", "symbol": "銘柄"
#   },
#   "戻り値": {"bars": "買値と売値の足"}
# }
def quote(start_ms, mid, spread="0.02", source="gmo_fx", symbol="USD_JPY"):
    half = Decimal(spread) / 2
    found = []
    for side, value in (("bid", Decimal(mid) - half), ("ask", Decimal(mid) + half)):
        values = (value, value, value, value)
        found.append(Bar(source, symbol, start_ms, side, *values, "quote", None))
    return found


# {
#   "責務": {"outcome_bars": "15分の予測の、最初の足と正解の終わりの足を作る"},
#   "処理": ["予測の1分前と14分後に始まる足を作る"],
#   "引数": {"pred_ms": "予測の時刻", "start": "最初の中値", "end": "終わりの中値"},
#   "戻り値": {"bars": "足"}
# }
def outcome_bars(pred_ms, start, end):
    return quote(pred_ms - MINUTE_MS, start) + quote(pred_ms + 14 * MINUTE_MS, end)


# {
#   "責務": {"trade": "建ての注文と取引の行を作る"},
#   "処理": ["同じ組の注文と取引にする"],
#   "引数": {
#     "pred_ms": "予測の時刻", "pnl": "損益の文字列", "day": "決済の取引日", "account": "口座",
#     "source": "取得元", "symbol": "銘柄", "quote_tail": "気配の印", "version": "版"
#   },
#   "戻り値": {"rows": "ordersとtradesの行"}
# }
def trade(
    pred_ms,
    pnl,
    day=FIRST,
    account="judge",
    source="gmo_fx",
    symbol="USD_JPY",
    quote_tail=0,
    version="v1",
):
    shared = {
        "account": account,
        "version": version,
        "pred_ms": pred_ms,
        "source": source,
        "symbol": symbol,
        "direction": 1,
        "quantity": Decimal("1000"),
    }
    order = shared | {"kind": "open", "type": "market", "rate": Decimal("1")}
    done = shared | {
        "entry_ms": pred_ms + MINUTE_MS,
        "exit_ms": pred_ms + 15 * MINUTE_MS,
        "entry_price": Decimal("100"),
        "exit_price": Decimal("100"),
        "fee_yen": Decimal("0"),
        "pnl_yen": Decimal(pnl),
        "reason": "horizon",
        "exit_day": day,
    }
    return [Row("orders", order | {"quote_tail": quote_tail}), Row("trades", done)]


# {
#   "責務": {"daily": "口座の日の記録の行を作る"},
#   "処理": ["指定の状態の行にする"],
#   "引数": {"day": "取引日", "status": "状態", "account": "口座", "reason": "理由"},
#   "戻り値": {"row": "dailyの行"}
# }
def daily(day, status="ok", account="judge", reason=None):
    values = {
        "account": account,
        "day": day,
        "status": status,
        "reason": reason,
        "start_balance_yen": Decimal("100000"),
        "realized_yen": Decimal("0"),
        "trades": 0,
        "close_all_ms": 0,
    }
    return Row("daily", values)


# {
#   "責務": {"mark": "持ち越した建玉の評価か費用の行を作る"},
#   "処理": ["判定の口座の行にする"],
#   "引数": {"pred_ms": "予測の時刻", "day": "取引日", "amount": "円の文字列", "kind": "種類"},
#   "戻り値": {"row": "marksの行"}
# }
def mark(pred_ms, day, amount, kind="mark"):
    values = {
        "account": "judge",
        "version": "v1",
        "pred_ms": pred_ms,
        "kind": kind,
        "day": day,
        "ts_ms": 0,
        "amount_yen": Decimal(amount),
    }
    return Row("marks", values)


# {
#   "責務": {"portfolio": "組み合わせの試行を作る"},
#   "処理": ["取引日の始まりの1時間前に記録した、採用の試行にする"],
#   "引数": {"number": "番号", "day": "最初に使える取引日", "changes": "置き換える項目"},
#   "戻り値": {"trial": "試行"}
# }
def portfolio(number, day, **changes):
    logged = datetime.fromtimestamp((day * DAY_MS - 3 * 3_600_000) / 1000, UTC)
    values = {
        "id": number,
        "logged_at": logged.isoformat(timespec="seconds"),
        "kind": "portfolio",
        "status": "ok",
        "adopted": True,
    }
    return values | changes


# {
#   "責務": {"pick": "条件に合う行を1つだけ選ぶ"},
#   "処理": ["全部の条件が一致する行を探し、1件であることを調べる"],
#   "引数": {"rows": "行", "wanted": "項目と値"},
#   "戻り値": {"row": "行"}
# }
def pick(rows, **wanted):
    found = [row for row in rows if all(row[name] == value for name, value in wanted.items())]
    assert len(found) == 1, (wanted, found)
    return found[0]


# {
#   "責務": {"criterion": "期間の基準の1件を選ぶ"},
#   "処理": ["名前で選ぶ"],
#   "引数": {"period": "期間の成績", "name": "基準の名前"},
#   "戻り値": {"item": "基準"}
# }
def criterion(period, name):
    return pick(period["criteria"], name=name)


# {
#   "責務": {"report_of": "保存先から、レポートの中身を作る"},
#   "処理": ["予測の結果、取引、判断の材料を集める"],
#   "引数": {
#     "paper": "仮想取引の記録", "market": "価格", "first": "最初の取引日",
#     "last": "最後の取引日", "trials": "試行"
#   },
#   "戻り値": {"report": "write_analysisに渡す表"}
# }
def report_of(paper, market, first=FIRST, last=FIRST + 1, trials=()):
    return {
        "first_day": first,
        "last_day": last,
        "latest_closed_day": paper.latest_daily_day(),
        "accuracy": accuracy_rows(prediction_outcomes(paper, market, first, last)),
        "trades": trade_rows(paper, first, last),
        "symbol_days": symbol_day_rows(paper, first, last),
        "evidence": judge_evidence(paper, list(trials), make_config(), last),
    }


# {
#   "責務": {"read_csv": "レポートのCSVを読む"},
#   "処理": ["BOMを除いて読む"],
#   "引数": {"path": "ファイル"},
#   "戻り値": {"rows": "見出しと値の表の一覧"}
# }
def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


# {
#   "責務": {"test_metrics_match_hand_example": "手計算の例と全部の指標が一致することを確認する"},
#   "処理": [
#     "3件の予測と取引を書いて、正解率、自信、値幅、損益、判断の材料を調べる"
#   ],
#   "引数": {"stores": "保存先"},
#   "戻り値": []
# }
def test_metrics_match_hand_example(stores):
    paper, market = stores
    first, second, third = at(0, 10), at(0, 11), at(0, 12)
    market.upsert_bars(
        outcome_bars(first, "100", "100.5")
        + outcome_bars(second, "100", "99")
        + outcome_bars(third, "100", "99.8")
    )
    append(
        paper,
        [
            prediction(first, confidence=0.6, ev=0.4),
            prediction(second, confidence=0.7, ev=0.5),
            prediction(third, direction=-1, confidence=0.55, ev=-0.8),
            *trade(first, "300"),
            *trade(second, "-100"),
            *trade(third, "-250", day=FIRST + 1),
            daily(FIRST),
            daily(FIRST + 1),
        ],
    )

    rows = accuracy_rows(prediction_outcomes(paper, market, FIRST, FIRST + 1))

    total = pick(rows, split="all")
    assert (total["predictions"], total["scored"], total["correct"]) == (3, 3, 2)
    assert total["accuracy"] == pytest.approx(2 / 3)
    assert total["brier_count"] == 3
    assert total["brier"] == pytest.approx((0.16 + 0.49 + 0.2025) / 3)
    assert total["range_count"] == 3
    assert total["mean_abs_error_pct"] == pytest.approx((0.1 + 1.5 + 0.6) / 3)
    assert total["achievement_median"] == pytest.approx(1.25)
    # 銘柄をまたぐ分け方は、価格の単位が違うので価格の誤差を出さない
    assert total["mean_abs_error"] is None
    symbol = pick(rows, split="symbol_horizon")
    assert (symbol["source"], symbol["symbol"], symbol["horizon_min"]) == (
        "gmo_fx",
        "USD_JPY",
        15,
    )
    assert symbol["mean_abs_error"] == pytest.approx((0.1 + 1.5 + 0.6) / 3)
    assert pick(rows, split="day")["trading_day"] == day_text(FIRST)
    assert [row["jst_hour"] for row in rows if row["split"] == "hour"] == [10, 11, 12]
    bands = {row["confidence_band"]: row for row in rows if row["split"] == "confidence"}
    assert CONFIDENCE_EDGES == (0.5, 0.55, 0.6, 0.65, 0.7)
    assert [bands[name]["predictions"] for name in bands] == [0, 0, 0, 1, 1, 0, 1]
    assert list(bands) == [
        "値なし",
        "0.50未満",
        "0.50以上0.55未満",
        "0.55以上0.60未満",
        "0.60以上0.65未満",
        "0.65以上0.70未満",
        "0.70以上",
    ]
    assert bands["0.55以上0.60未満"]["accuracy"] == 1.0
    assert bands["0.55以上0.60未満"]["mean_confidence"] == pytest.approx(0.55)
    assert bands["0.70以上"]["accuracy"] == 0.0
    assert bands["0.70以上"]["brier"] == pytest.approx(0.49)

    judge = pick(trade_rows(paper, FIRST, FIRST + 1), split="account", account="judge")

    assert (judge["count"], judge["wins"]) == (3, 1)
    assert judge["win_rate"] == pytest.approx(1 / 3)
    assert judge["gross_profit_yen"] == Decimal("300")
    assert judge["gross_loss_yen"] == Decimal("350")
    assert judge["profit_factor"] == pytest.approx(300 / 350)
    assert judge["profit_factor_note"] == ""
    assert judge["total_yen"] == Decimal("-50")
    assert judge["mean_yen"] == pytest.approx(-50 / 3)
    # 予想の利益は (0.4-0.1 + 0.5-0.1 + 0.8-0.1) × 1000 = 1400円
    assert judge["expected_count"] == 3
    assert float(judge["expected_yen"]) == pytest.approx(1400)
    assert judge["hit_ratio"] == pytest.approx(-50 / 1400)
    # 日の損益は200と-250。累計の最高200から-50まで下がる
    assert judge["max_drawdown_yen"] == pytest.approx(250)
    # 2日を選び直す平均は、100(確率1/4)、-50/3(1/2)、-250(1/4)
    assert judge["traded_days"] == 2
    assert judge["mean_interval_low"] == pytest.approx(-250)
    assert judge["mean_interval_high"] == pytest.approx(100)

    evidence = judge_evidence(paper, [], make_config(), FIRST + 1)
    main_period = evidence["main"]

    assert (main_period["days"], main_period["win_days"]) == (2, 1)
    assert main_period["win_day_ratio"] == 0.5
    assert main_period["total_yen"] == Decimal("-50")
    assert main_period["mean_yen"] == pytest.approx(-25)
    assert main_period["worst_yen"] == Decimal("-250")
    assert criterion(main_period, "win_days")["shortfall"] == pytest.approx(0.3)
    assert criterion(main_period, "interval_low_positive")["value"] == pytest.approx(-250)
    assert criterion(main_period, "interval_low_positive")["shortfall"] == pytest.approx(250)
    assert criterion(main_period, "days")["shortfall"] == 58
    assert main_period["result"] == "日数不足"


# {
#   "責務": {"test_zero_counts_shown_without_ratio": "件数0は割合を出さないことを確認する"},
#   "処理": [
#     "記録がない状態の件数と割合と、書いたCSVを調べる",
#     "損失がない取引は、割合の代わりに損失なしになることを調べる"
#   ],
#   "引数": {"stores": "保存先", "tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_zero_counts_shown_without_ratio(stores, tmp_path):
    paper, market = stores

    report = report_of(paper, market)

    total = pick(report["accuracy"], split="all")
    assert total["predictions"] == 0
    for name in ("accuracy", "brier", "mean_abs_error_pct", "achievement_median"):
        assert total[name] is None
    bands = [row for row in report["accuracy"] if row["split"] == "confidence"]
    assert len(bands) == 7
    assert all(row["predictions"] == 0 and row["accuracy"] is None for row in bands)
    judge = pick(report["trades"], split="account", account="judge")
    assert judge["count"] == 0
    for name in ("win_rate", "profit_factor", "mean_yen", "hit_ratio", "max_drawdown_yen"):
        assert judge[name] is None
    assert judge["profit_factor_note"] == ""
    period = report["evidence"]["main"]
    assert (period["days"], period["win_day_ratio"], period["worst_yen"]) == (0, None, None)
    assert period["interval"] is None
    assert period["result"] == "日数不足"
    assert report["evidence"]["current"] is None

    paths = write_analysis(report, tmp_path / "out")

    assert [path.name for path in paths] == [
        "accuracy.csv",
        "confidence.csv",
        "trades.csv",
        "monthly.csv",
        "evidence.csv",
        "symbol_daily.csv",
        "report.html",
    ]
    row = pick(read_csv(paths[0]), split="all")
    assert (row["predictions"], row["accuracy"]) == ("0", "")
    for path in paths:
        assert "仮想" in path.read_text(encoding="utf-8-sig")
    page = paths[-1].read_text(encoding="utf-8")
    assert "未記録" in page
    assert page.count("<caption>") == page.count("<caption>仮想")

    append(paper, [*trade(at(0, 10), "10"), daily(FIRST)])
    won = pick(trade_rows(paper, FIRST, FIRST), split="account", account="judge")
    assert won["profit_factor"] is None
    assert won["profit_factor_note"] == "損失なし"
    # 1日だけの再標本化は幅が0になるので、区間を出さない
    assert (won["mean_interval_low"], won["mean_interval_high"]) == (None, None)
    # 予測の行がない取引は、取引の数に残し、損益の正解率に入れない
    assert (won["count"], won["expected_count"], won["hit_ratio"]) == (1, 0, None)


# {
#   "責務": {
#     "test_flat_and_unresolved_counted_separately":
#       "変化なしと未確定を正解率に入れず、別に数えることを確認する"
#   },
#   "処理": [
#     "差と同じ変化、差より大きい変化、足がない予測、方向なし、値がない予測を書いて数える"
#   ],
#   "引数": {"stores": "保存先"},
#   "戻り値": []
# }
def test_flat_and_unresolved_counted_separately(stores):
    paper, market = stores
    times = [at(0, hour) for hour in range(8, 17)]
    market.upsert_bars(
        outcome_bars(times[0], "100", "100.02")
        + outcome_bars(times[1], "100", "99.98")
        + outcome_bars(times[2], "100", "100.021")
        + outcome_bars(times[3], "100", "99")
        + quote(times[4] - MINUTE_MS, "100")
        + quote(times[5] + 14 * MINUTE_MS, "101")
        + outcome_bars(times[6], "100", "101")
        # 片側だけの足は、気配の中値にしない
        + outcome_bars(times[8], "100", "101")[:3]
    )
    append(
        paper,
        [
            prediction(times[0]),
            prediction(times[1]),
            prediction(times[2], ev=0.0),
            prediction(times[3], confidence=None, status="late"),
            prediction(times[4]),
            prediction(times[5]),
            prediction(times[6], direction=0, entry=0, status="no_entry"),
            prediction(times[7], direction=None, confidence=None, ev=None, status="no_bar"),
            prediction(times[8]),
        ],
    )

    outcomes = list(prediction_outcomes(paper, market, FIRST, FIRST))
    total = pick(accuracy_rows(outcomes), split="all")

    assert [item["result"] for item in outcomes] == [
        "flat",
        "flat",
        "scored",
        "scored",
        "unresolved",
        "unresolved",
        "neutral",
        "no_signal",
        "unresolved",
    ]
    counts = ("predictions", "no_signal", "unresolved", "flat", "neutral", "scored", "correct")
    assert [total[name] for name in counts] == [9, 1, 3, 2, 1, 2, 1]
    assert total["accuracy"] == 0.5
    # 自信がない行は、ブライアスコアに入れない
    assert total["brier_count"] == 1
    assert total["brier"] == pytest.approx(0.16)
    # 値幅は、変化が分かってevが0でない行。変化なし2件、向きあり1件、方向なし1件
    assert total["range_count"] == 4


# {
#   "責務": {"test_label_end_follows_horizon": "正解の終わりが時間幅の決まりに従うことを確認する"},
#   "処理": ["当日の終わりまでの予測は、次の全決済の1分前の足を使うことを調べる"],
#   "引数": {"stores": "保存先"},
#   "戻り値": []
# }
def test_label_end_follows_horizon(stores):
    paper, market = stores
    pred = at(0, 10)
    close = at(1, 3, 30)
    market.upsert_bars(quote(pred - MINUTE_MS, "100") + quote(close - MINUTE_MS, "102"))
    append(paper, [prediction(pred, horizon_min=1440)])

    (found,) = prediction_outcomes(paper, market, FIRST, FIRST)

    assert (found["result"], found["change"], found["correct"]) == ("scored", 2.0, True)


# {
#   "責務": {
#     "test_evidence_counts_no_trade_days":
#       "取引のないokの日を0で数え、除いた日を一覧にすることを確認する"
#   },
#   "処理": [
#     "ok、市場の休み、記録なし、版なし、持ち越しのある日を書く",
#     "日数、0の日、除いた日と損益、今の組み合わせの期間、試行の一覧を調べる"
#   ],
#   "引数": {"stores": "保存先"},
#   "戻り値": []
# }
def test_evidence_counts_no_trade_days(stores):
    paper, _ = stores
    carried = at(4, 10)
    append(
        paper,
        [
            *trade(at(0, 10), "500"),
            *trade(carried, "150", day=FIRST + 5),
            mark(carried, FIRST + 4, "-30"),
            daily(FIRST),
            daily(FIRST + 1),
            daily(FIRST + 2, "market_closed"),
            daily(FIRST + 4, "no_model", reason="版がありません"),
            daily(FIRST + 5),
            # 他の口座の記録は、判定の材料に入れない
            daily(FIRST + 3, account="research"),
        ],
    )
    assert paper.day_pnl("judge", FIRST + 4) == Decimal("-30")
    assert paper.day_pnl("judge", FIRST + 5) == Decimal("180")
    confirm = {
        "days": 61,
        "win_day_ratio": 0.9,
        "mean": 10.0,
        "interval": [1.0, 20.0],
        "worst": -5.0,
    }
    trials = [
        portfolio(1, FIRST, confirm=confirm),
        portfolio(2, FIRST + 2, confirm=confirm),
        portfolio(3, FIRST + 3, adopted=False, status="failed", reason="失敗しました"),
        {"id": 4, "logged_at": portfolio(4, FIRST)["logged_at"], "kind": "train"},
    ]

    evidence = judge_evidence(paper, trials, make_config(), FIRST + 5)

    period = evidence["main"]
    assert (period["first_day"], period["last_day"]) == (FIRST, FIRST + 5)
    assert (period["days"], period["traded_days"], period["win_days"]) == (3, 2, 2)
    assert period["win_day_ratio"] == pytest.approx(2 / 3)
    assert period["total_yen"] == Decimal("680")
    assert period["worst_yen"] == Decimal("0")
    found = [(row["trading_day"], row["status"], row["pnl_yen"]) for row in period["excluded"]]
    assert found == [
        (FIRST + 2, "market_closed", 0),
        (FIRST + 3, "no_record", 0),
        (FIRST + 4, "no_model", Decimal("-30")),
    ]
    assert period["excluded_counts"] == {"market_closed": 1, "no_model": 1, "no_record": 1}
    assert period["excluded_pnl_yen"] == Decimal("-30")
    assert len(period["day_rows"]) == 6
    current = evidence["current"]
    assert evidence["current_trial"] == 2
    assert (current["first_day"], current["days"]) == (FIRST + 2, 1)
    assert current["total_yen"] == Decimal("180")
    assert current["excluded_counts"] == {"market_closed": 1, "no_model": 1, "no_record": 1}
    assert [(row["id"], row["current"]) for row in evidence["trials"]] == [
        (1, False),
        (2, True),
        (3, False),
    ]
    assert evidence["trials"][0]["win_day_ratio"] == 0.9
    assert evidence["trials"][2]["note"] == "失敗しました"


# {
#   "責務": {
#     "test_evidence_chooses_portfolio_like_runner":
#       "前の組み合わせの持ち越しの損益がある場合も、分析と常駐の組み合わせが一致することを確認する"
#   },
#   "処理": [
#     "候補を2日比べる間に、前の版の建玉の大きい損が候補の口座に届く記録を作る",
#     "常駐が読む日の記録で選んだ組み合わせと期間を、分析の判断の材料と比べる",
#     "分析の日の損益は、口座全体の値のままであることを調べる"
#   ],
#   "引数": {"stores": "保存先"},
#   "戻り値": []
# }
def test_evidence_chooses_portfolio_like_runner(stores):
    paper, _ = stores
    config = make_config(promotion_min_days=2, promotion_max_days=3)
    rows = [daily(FIRST), daily(FIRST, "no_candidate", account="candidate")]
    for offset in (1, 2):
        pred_ms, day = at(offset, 10), FIRST + offset
        rows += [daily(day), daily(day, account="candidate")]
        rows += trade(pred_ms, "10", day=day)
        rows += trade(pred_ms, "100", day=day, account="candidate", version="v2")
    # 前の候補の版の持ち越しの建玉。比べる損益には入れない
    rows += trade(at(0, 10), "-100000", day=FIRST + 1, account="candidate", version="v0")
    rows += [daily(FIRST + 3), daily(FIRST + 3, "no_candidate", account="candidate")]
    append(paper, rows)
    trials = [
        portfolio(number, day, chosen=portfolio_record([(version, "gmo_fx", "USD_JPY")])["chosen"])
        for number, day, version in ((1, FIRST, "v1"), (2, FIRST + 1, "v2"))
    ]
    history = _load_history(paper)
    chosen = {
        day: judge_portfolio(trials, history, day, config).incumbent["id"]
        for day in range(FIRST, FIRST + 4)
    }
    assert list(chosen.values()) == [1, 1, 1, 2]

    evidence = judge_evidence(paper, trials, config, FIRST + 3)

    assert evidence["current_trial"] == chosen[FIRST + 3]
    current = evidence["current"]
    assert [row["trading_day"] for row in current["day_rows"]] == [FIRST + 3]
    assert [row["pnl_yen"] for row in evidence["main"]["day_rows"]] == [0, 10, 10, 0]


# {
#   "責務": {
#     "test_judge_portfolio_uses_trials_before_day": "日の始めより前の試行だけを選ぶことを確認する"
#   },
#   "処理": ["日の始めの前後に記録した試行と、不採用の試行を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_judge_portfolio_uses_trials_before_day():
    trials = [portfolio(1, FIRST), portfolio(2, FIRST + 1), portfolio(3, FIRST, adopted=False)]

    config = make_config()
    assert judge_portfolio(trials, (), FIRST - 1, config).incumbent is None
    assert judge_portfolio(trials, (), FIRST, config).incumbent["id"] == 1
    assert judge_portfolio(trials, (), FIRST + 1, config).incumbent["id"] == 2


# {
#   "責務": {"test_evidence_needs_sixty_days": "59日は日数不足になることを確認する"},
#   "処理": ["利益の日を59日書いて判定し、60日目を足して判定する"],
#   "引数": {"stores": "保存先"},
#   "戻り値": []
# }
def test_evidence_needs_sixty_days(stores):
    paper, _ = stores
    rows = []
    for number in range(60):
        rows += trade(at(number, 10), "100", day=FIRST + number)
        rows.append(daily(FIRST + number))
    append(paper, rows)
    config = make_config()

    short = judge_evidence(paper, [], config, FIRST + 58)["main"]
    enough = judge_evidence(paper, [], config, FIRST + 59)["main"]

    assert (short["days"], short["result"]) == (59, "日数不足")
    assert {item["result"] for item in short["criteria"]} == {"日数不足"}
    assert criterion(short, "days")["shortfall"] == 1
    assert (enough["days"], enough["result"]) == (60, "満たす")
    assert {item["result"] for item in enough["criteria"]} == {"満たす"}
    assert criterion(enough, "days")["shortfall"] == 0


# {
#   "責務": {"test_evidence_criteria_edges": "基準の境目の判定を確認する"},
#   "処理": [
#     "勝ちの日の割合がちょうど下限と1日少ない場合を調べる",
#     "最悪の日がちょうど上限と超える場合、区間の下限が0の場合を調べる"
#   ],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("wins", "worst", "expected"),
    [
        (48, "-10000", ("満たす", "満たさない", "満たす")),
        (47, "-10000.01", ("満たさない", "満たさない", "満たさない")),
        (0, "0", ("満たさない", "満たさない", "満たす")),
    ],
)
def test_evidence_criteria_edges(tmp_path, wins, worst, expected):
    rows = []
    for number in range(60):
        pred = at(number, 10)
        value = "100" if number < wins else worst
        rows += trade(pred, value, day=FIRST + number)
        rows.append(daily(FIRST + number))
    with PaperStore(tmp_path / "paper.sqlite") as paper:
        append(paper, rows)
        period = judge_evidence(paper, [], make_config(), FIRST + 59)["main"]

    names = ("win_days", "interval_low_positive", "worst_within_limit")
    assert tuple(criterion(period, name)["result"] for name in names) == expected
    assert period["result"] == "満たさない"
    over = criterion(period, "worst_within_limit")["shortfall"]
    assert over == pytest.approx(0.01 if worst == "-10000.01" else 0)


# {
#   "責務": {"report_options": "一時フォルダのデータを読む設定を書き、コマンドの引数を返す"},
#   "処理": ["設定の保存先を、一時フォルダのdataの下に置き換える"],
#   "引数": {"folder": "一時フォルダ"},
#   "戻り値": {"options": "paper-reportの引数"}
# }
def report_options(folder):
    text = DEFAULT_TOML.read_text(encoding="utf-8")
    text = text.replace('"data/', json.dumps((folder / "data").as_posix() + "/")[:-1])
    config = folder / "config.toml"
    config.write_text(text, encoding="utf-8")
    predict = DEFAULT_TOML.with_name("predict.toml")
    return ["--config", str(config), "--predict-config", str(predict), "paper-report"]


# {
#   "責務": {"test_report_reads_only": "レポートが保存先と記録のファイルを変えないことを確認する"},
#   "処理": [
#     "一時の設定でコマンドを実行し、2つのファイルの中身と出力を調べる",
#     "読み取り専用の記録は書けないことと、記録がない場合の失敗を調べる"
#   ],
#   "引数": {"tmp_path": "一時フォルダ", "capsys": "出力"},
#   "戻り値": []
# }
def test_report_reads_only(tmp_path, capsys):
    data = tmp_path / "data"
    options = report_options(tmp_path)
    # 記録がない場合は失敗し、ファイルを作らない
    assert main(options) == 1
    assert not (data / "paper.sqlite").exists()
    pred = at(0, 10)
    with Store(data / "fx_trader.sqlite3") as market:
        market.upsert_bars(outcome_bars(pred, "100", "101"))
        market.save_trial({"kind": "portfolio", "status": "ok", "adopted": False})
    with PaperStore(data / "paper.sqlite") as paper:
        append(paper, [prediction(pred), *trade(pred, "5"), daily(FIRST)])
    files = (data / "paper.sqlite", data / "fx_trader.sqlite3")
    before = [path.read_bytes() for path in files]

    assert main(options) == 0

    assert [path.read_bytes() for path in files] == before
    out = data / "reports" / "paper" / f"analysis-{day_text(FIRST)}"
    assert sorted(path.name for path in out.iterdir()) == [
        "accuracy.csv",
        "confidence.csv",
        "evidence.csv",
        "monthly.csv",
        "report.html",
        "symbol_daily.csv",
        "trades.csv",
    ]
    assert pick(read_csv(out / "accuracy.csv"), split="all")["scored"] == "1"
    printed = capsys.readouterr().out
    assert "仮想" in printed and "日数不足" in printed
    with PaperStore.read_only(data / "paper.sqlite") as reader:
        with pytest.raises(Exception, match="readonly"):
            reader.start_run(1, "0.1.0", {})
    # 常駐の処理が開いている間も読める
    with PaperStore(data / "paper.sqlite") as writer:
        append(writer, [daily(FIRST + 1)])
        assert main([*options, "--from", day_text(FIRST), "--to", day_text(FIRST + 1)]) == 0
    later = out.with_name(f"analysis-{day_text(FIRST + 1)}")
    days = [row for row in read_csv(later / "evidence.csv") if row["section"] == "day"]
    assert [row["trading_day"] for row in days] == [day_text(FIRST), day_text(FIRST + 1)]
    assert main([*options, "--from", day_text(FIRST + 1), "--to", day_text(FIRST)]) == 1


# {
#   "責務": {"test_monthly_split_by_market": "月と年の合計で2つの市場を合算しないことを確認する"},
#   "処理": ["同じ月と次の月の、2つの市場の取引を書いて、行ごとの合計を調べる"],
#   "引数": {"stores": "保存先"},
#   "戻り値": []
# }
def test_monthly_split_by_market(stores):
    paper, _ = stores
    # FIRSTは2026-03-04。28日後は4月
    crypto = {"source": "gmo_crypto", "symbol": "BTC_JPY"}
    append(
        paper,
        [
            *trade(at(0, 10), "100"),
            *trade(at(0, 11), "-7", version="c1", **crypto),
            *trade(at(0, 12), "-3", version="c2", quote_tail=1, **crypto),
            *trade(at(28, 10), "40", day=FIRST + 28),
        ],
    )

    rows = trade_rows(paper, FIRST, FIRST + 28)

    periodic = [row for row in rows if row["split"] in ("month", "year")]
    assert {row["market"] for row in periodic} == {"FX", "暗号資産"}
    judge = [row for row in periodic if row["account"] == "judge"]
    march = {
        (row["market"], row["quote_tail"]): (row["count"], row["total_yen"])
        for row in judge
        if row["period"] == "2026-03"
    }
    assert march == {
        ("FX", "全部"): (1, Decimal("100")),
        ("FX", "含まない"): (1, Decimal("100")),
        ("暗号資産", "全部"): (2, Decimal("-10")),
        ("暗号資産", "含まない"): (1, Decimal("-7")),
        ("暗号資産", "含む"): (1, Decimal("-3")),
    }
    assert pick(judge, period="2026-04", quote_tail="全部")["total_yen"] == Decimal("40")
    year = pick(judge, period="2026", market="FX", quote_tail="全部")
    assert year["total_yen"] == Decimal("140")
    year = pick(judge, period="2026", market="暗号資産", quote_tail="全部")
    assert year["total_yen"] == Decimal("-10")
    tail = pick(rows, split="quote_tail", account="judge", quote_tail="含む")
    assert (tail["count"], tail["total_yen"]) == (1, Decimal("-3"))
    market_row = pick(rows, split="market", account="judge", market="FX")
    assert market_row["total_yen"] == Decimal("140")


# 取引の日の索引と、評価と費用の索引
_DAY_INDEXES = ("marks_account_day", "trades_account_day", "trades_exit_day")


# {
#   "責務": {"index_names": "記録のファイルにある、名前を付けた索引を返す"},
#   "処理": ["接続して索引の名前を読む"],
#   "引数": {"path": "記録のファイル"},
#   "戻り値": {"names": "名前の集合"}
# }
def index_names(path):
    with closing(sqlite3.connect(path)) as db:
        found = db.execute("SELECT name FROM sqlite_master WHERE type='index' AND sql NOT NULL")
        return {row[0] for row in found}


# {
#   "責務": {"carried_rows": "2つの口座の、持ち越しを含む取引と評価の行を作る"},
#   "処理": ["同じ日の決済、持ち越して後の日に決済する建玉、決済前の建玉、他の口座を作る"],
#   "引数": {},
#   "戻り値": {"rows": "行"}
# }
def carried_rows():
    carried, open_still = at(1, 10), at(2, 10)
    return [
        *trade(at(0, 10), "500.125"),
        *trade(at(0, 11), "-20.5", version="v2"),
        *trade(carried, "150.75", day=FIRST + 3),
        mark(carried, FIRST + 1, "-30.25"),
        mark(carried, FIRST + 1, "-1.5", kind="carry"),
        mark(carried, FIRST + 2, "12"),
        mark(carried, FIRST + 2, "-1.5", kind="carry"),
        mark(open_still, FIRST + 2, "-7.125"),
        *trade(at(0, 10), "99", account="research"),
    ]


# 手で求めた、carried_rowsの判定の口座の日の損益
_CARRIED_PNL = {
    FIRST: Decimal("479.625"),
    FIRST + 1: Decimal("-31.75"),
    FIRST + 2: Decimal("3.375"),
    FIRST + 3: Decimal("172.00"),
}


# {
#   "責務": {"test_day_pnls_matches_daily_formula": "まとめた日の損益が手計算と合うことを確認する"},
#   "処理": [
#     "持ち越しを含む行を書く",
#     "手で求めた値と比べる。1日分の関数も同じ値で、行がない日は0になることを調べる"
#   ],
#   "引数": {"stores": "保存先"},
#   "戻り値": []
# }
def test_day_pnls_matches_daily_formula(stores):
    paper, _ = stores
    append(paper, carried_rows())

    found = paper.day_pnls("judge", FIRST, FIRST + 4)

    assert found == _CARRIED_PNL
    assert paper.day_pnls("judge", FIRST + 1, FIRST + 2) == {
        day: _CARRIED_PNL[day] for day in (FIRST + 1, FIRST + 2)
    }
    assert paper.day_pnls("research", FIRST, FIRST + 4) == {FIRST: Decimal("99")}
    assert paper.day_pnls("none", FIRST, FIRST + 4) == {}
    for day in range(FIRST, FIRST + 5):
        assert paper.day_pnl("judge", day) == _CARRIED_PNL.get(day, Decimal(0))
    assert str(paper.day_pnl("judge", FIRST + 4)) == "0"


# {
#   "責務": {"traced": "処理が実行した、取引か評価の表を読む問い合わせと、その実行の計画を返す"},
#   "処理": ["実行した文を集め、文ごとに計画を調べる"],
#   "引数": {"paper": "仮想取引の記録", "action": "調べる処理"},
#   "戻り値": ["読み取りの文", "取引と評価の表の読み方の説明"]
# }
def traced(paper, action):
    statements = []
    paper._db.set_trace_callback(statements.append)
    try:
        action()
    finally:
        paper._db.set_trace_callback(None)
    reads = [text for text in statements if re.search(r"\b(FROM|JOIN) (trades|marks)\b", text)]
    plans = [
        row[3]
        for text in reads
        for row in paper._db.execute(f"EXPLAIN QUERY PLAN {text}")
        if re.match(r"(SCAN|SEARCH) (t|m|trades|marks)\b", row[3])
    ]
    return reads, plans


# {
#   "責務": {
#     "test_day_queries_do_not_read_all_trades":
#       "日の締めと判断の材料が、全部の取引を読まないことを確認する"
#   },
#   "処理": [
#     "日のレポートと判断の材料の問い合わせの計画が、日の索引か注文の組の索引を使うことを調べる",
#     "判断の材料の問い合わせの数が、日の数で増えないことを調べる"
#   ],
#   "引数": {"stores": "保存先", "tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_day_queries_do_not_read_all_trades(stores, tmp_path):
    paper, _ = stores
    days = [daily(FIRST + number) for number in range(20)]
    append(paper, [*carried_rows(), *days])
    actions = (
        lambda: write_daily_report(paper, FIRST + 3, tmp_path),
        lambda: judge_evidence(paper, [], make_config(), FIRST + 19),
        lambda: trade_rows(paper, FIRST, FIRST + 3),
    )

    for action in actions:
        reads, plans = traced(paper, action)

        assert reads and plans
        for plan in plans:
            assert plan.startswith("SEARCH"), plan
            if re.match(r"SEARCH (t|trades)\b", plan):
                assert "INDEX trades_" in plan and "exit_day" in plan, plan
            elif "version=? AND pred_ms=?" not in plan:
                assert "INDEX marks_" in plan and "day" in plan, plan
    few, _ = traced(paper, lambda: judge_evidence(paper, [], make_config(), FIRST + 4))
    many, _ = traced(paper, lambda: judge_evidence(paper, [], make_config(), FIRST + 19))
    assert len(few) == len(many)


# {
#   "責務": {
#     "test_existing_file_gets_indexes_only_when_writable":
#       "索引のない記録に、書ける接続だけが索引を作ることを確認する"
#   },
#   "処理": [
#     "索引を除いた記録を作る",
#     "読み取り専用で開いて同じ損益が読め、ファイルが変わらないことを調べる",
#     "書ける接続で開くと索引ができ、損益が同じことを調べる"
#   ],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_existing_file_gets_indexes_only_when_writable(tmp_path):
    path = tmp_path / "paper.sqlite"
    with PaperStore(path) as paper:
        append(paper, carried_rows())
    assert set(_DAY_INDEXES) <= index_names(path)
    with closing(sqlite3.connect(path)) as db:
        for name in _DAY_INDEXES:
            db.execute(f"DROP INDEX {name}")
        db.commit()
    before = path.read_bytes()

    with PaperStore.read_only(path) as reader:
        assert reader.day_pnls("judge", FIRST, FIRST + 4) == _CARRIED_PNL

    assert path.read_bytes() == before
    assert not set(_DAY_INDEXES) & index_names(path)
    with PaperStore(path) as paper:
        assert paper.day_pnls("judge", FIRST, FIRST + 4) == _CARRIED_PNL
    assert set(_DAY_INDEXES) <= index_names(path)


# {
#   "責務": {"test_accuracy_splits_versions": "銘柄と時間幅の行が、版ごとに分かれることを確認する"},
#   "処理": ["同じ銘柄と時間幅の2つの版の予測を書き、行とCSVとHTMLを調べる"],
#   "引数": {"stores": "保存先", "tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_accuracy_splits_versions(stores, tmp_path):
    paper, market = stores
    pred = at(0, 10)
    market.upsert_bars(outcome_bars(pred, "100", "101"))
    append(
        paper,
        [prediction(pred, version="good"), prediction(pred, version="bad", direction=-1)],
    )

    report = report_of(paper, market, last=FIRST)

    rows = [row for row in report["accuracy"] if row["split"] == "symbol_horizon"]
    assert [(row["version"], row["predictions"], row["accuracy"]) for row in rows] == [
        ("bad", 1, 0.0),
        ("good", 1, 1.0),
    ]
    assert pick(report["accuracy"], split="all")["version"] is None
    paths = write_analysis(report, tmp_path / "out")
    written = [row for row in read_csv(paths[0]) if row["split"] == "symbol_horizon"]
    assert [row["version"] for row in written] == ["bad", "good"]
    assert "<td>good</td>" in paths[-1].read_text(encoding="utf-8")


# {
#   "責務": {"excluded_rows": "合格する60日と、損がある除いた日の行を作る"},
#   "処理": ["利益の日を60日書き、その後に版がない日の評価の損を足す"],
#   "引数": {"losses": "除いた日の評価の円の文字列"},
#   "戻り値": {"rows": "行"}
# }
def excluded_rows(losses):
    rows = []
    for number in range(60):
        rows += trade(at(number, 10), "100", day=FIRST + number)
        rows.append(daily(FIRST + number))
    for number, amount in enumerate(losses, start=60):
        rows += [daily(FIRST + number, "no_model"), mark(at(number, 10), FIRST + number, amount)]
    return rows


# {
#   "責務": {
#     "test_excluded_loss_days_cautioned":
#       "除いた日の負けを、判定を変えずに結果の横の注意にすることを確認する"
#   },
#   "処理": [
#     "負けの日の数と最悪の金額、上限を超える表示、ちょうど上限と利益の場合を調べる",
#     "CSVとHTMLの結果の横に注意があることを調べる"
#   ],
#   "引数": {
#     "tmp_path": "一時フォルダ", "losses": "除いた日の評価", "count": "負けの日の数",
#     "worst": "最悪の金額", "over": "上限を超えるか"
#   },
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("losses", "count", "worst", "over"),
    [
        (("-500", "-12000", "30"), 2, "-12,000.00", True),
        (("-10000",), 1, "-10,000.00", False),
        (("-10000.01",), 1, "-10,000.01", True),
        (("30",), 0, None, False),
    ],
)
def test_excluded_loss_days_cautioned(tmp_path, losses, count, worst, over):
    with (
        PaperStore(tmp_path / "paper.sqlite") as paper,
        Store(tmp_path / "fx.sqlite3") as market,
    ):
        append(paper, excluded_rows(losses))
        report = report_of(paper, market, last=FIRST + 59 + len(losses))

    period = report["evidence"]["main"]
    # 基準と判定の計算は変えない
    assert (period["days"], period["result"]) == (60, "満たす")
    assert period["excluded_loss_days"] == count
    assert period["excluded_worst_yen"] == (
        None if worst is None else Decimal(worst.replace(",", ""))
    )
    assert period["excluded_over_limit"] is over
    caution = period["caution"]
    paths = write_analysis(report, tmp_path / "out")
    overall = pick(read_csv(paths[4]), section="criterion", item="overall", scope="all")
    page = paths[-1].read_text(encoding="utf-8")
    if not count:
        assert caution is None and overall["caution"] == ""
        assert "注意:" not in page
        return
    assert f"{count}日" in caution and worst in caution and "仮想" in caution
    assert ("上限10,000円を超えています" in caution) is over
    assert (overall["result"], overall["caution"]) == ("満たす", caution)
    for name in ("win_days", "worst_within_limit"):
        assert criterion(period, name)["caution"] == caution
        assert criterion(period, name)["result"] == "満たす"
    assert f"仮想の結果: 満たす</strong> <strong>{caution}</strong>" in page


# {
#   "責務": {"test_interval_zero_shortfall_explained": "区間の下限が0の不足が読めることを確認する"},
#   "処理": ["損益が全部0の60日を調べて、注意とHTMLの不足の表示を調べる"],
#   "引数": {"stores": "保存先", "tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_interval_zero_shortfall_explained(stores, tmp_path):
    paper, market = stores
    append(paper, [daily(FIRST + number) for number in range(60)])

    report = report_of(paper, market, last=FIRST + 59)

    item = criterion(report["evidence"]["main"], "interval_low_positive")
    assert (item["value"], item["shortfall"], item["result"]) == (0.0, 0.0, "満たさない")
    assert item["caution"] == "下限がちょうど0です。0より大きい値が必要です"
    paths = write_analysis(report, tmp_path / "out")
    row = pick(read_csv(paths[4]), item="interval_low_positive", scope="all")
    assert row["caution"] == item["caution"]
    assert "<td>0より大きい値が必要</td>" in paths[-1].read_text(encoding="utf-8")


# {
#   "責務": {
#     "test_hit_ratio_includes_negative_expected":
#       "予想の利益が負の取引も分母に入れ、注記することを確認する"
#   },
#   "処理": ["予想の利益が正と負の取引を書き、分母と注記を調べる"],
#   "引数": {"stores": "保存先", "tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_hit_ratio_includes_negative_expected(stores, tmp_path):
    paper, market = stores
    first, second = at(0, 10), at(0, 11)
    append(
        paper,
        [
            prediction(first, ev=0.5, cost=0.1),
            prediction(second, ev=0.05, cost=0.15),
            *trade(first, "100"),
            *trade(second, "50"),
        ],
    )

    report = report_of(paper, market, last=FIRST)

    judge = pick(report["trades"], split="account", account="judge")
    # 分母は 400 + (-100) = 300円
    assert float(judge["expected_yen"]) == pytest.approx(300)
    assert judge["hit_ratio"] == pytest.approx(0.5)
    page = write_analysis(report, tmp_path / "out")[-1].read_text(encoding="utf-8")
    assert "予想の利益が負の取引も、分母にそのまま足します" in page


# {
#   "責務": {"write_one": "保存先に、指定の番号の1行を書く"},
#   "処理": ["仮想取引の記録は日の記録、価格の保存先は足を足す"],
#   "引数": {"store": "書ける保存先", "number": "番号"},
#   "戻り値": []
# }
def write_one(store, number):
    if isinstance(store, PaperStore):
        append(store, [daily(FIRST + number)])
    else:
        store.upsert_bars(quote(at(number, 10), "100"))


# {
#   "責務": {
#     "test_read_only_wal_files": "読み取り専用で開いた時の、補助のファイルの変化を確認する"
#   },
#   "処理": [
#     "書く接続がない場合は、空の-walと-shmができて残り、本体が変わらないことを調べる",
#     "書く接続がある場合は、ファイルが増えず、本体と-walが変わらないことを調べる"
#   ],
#   "引数": {"tmp_path": "一時フォルダ", "kind": "仮想取引の記録か価格の保存先の型"},
#   "戻り値": []
# }
@pytest.mark.parametrize("kind", [PaperStore, Store])
def test_read_only_wal_files(tmp_path, kind):
    path = tmp_path / "data.sqlite"
    wal, shm = (path.with_name(path.name + suffix) for suffix in ("-wal", "-shm"))
    with kind(path) as writer:
        write_one(writer, 0)
    assert sorted(item.name for item in tmp_path.iterdir()) == [path.name]
    main_file = path.read_bytes()

    with kind.read_only(path):
        pass

    assert path.read_bytes() == main_file
    assert wal.stat().st_size == 0 and shm.exists()
    with kind(path) as writer:
        write_one(writer, 1)
        names = sorted(item.name for item in tmp_path.iterdir())
        kept = path.read_bytes(), wal.read_bytes()
        with kind.read_only(path):
            pass
        assert sorted(item.name for item in tmp_path.iterdir()) == names
        assert (path.read_bytes(), wal.read_bytes()) == kept


# {
#   "責務": {"test_cli_shows_excluded_loss_caution": "コマンドの結果の行の注意を確認する"},
#   "処理": ["一時の設定で、除いた日に損がある記録のレポートを実行して、出力を調べる"],
#   "引数": {"tmp_path": "一時フォルダ", "capsys": "出力"},
#   "戻り値": []
# }
def test_cli_shows_excluded_loss_caution(tmp_path, capsys):
    data = tmp_path / "data"
    options = report_options(tmp_path)
    with Store(data / "fx_trader.sqlite3"):
        pass
    with PaperStore(data / "paper.sqlite") as paper:
        append(paper, excluded_rows(("-12000",)))

    assert main(options) == 0

    lines = capsys.readouterr().out.splitlines()
    (line,) = [text for text in lines if "全期間" in text]
    assert "満たす 注意: 除いた日に、仮想の負けの日が1日あります" in line
    assert "-12,000.00円" in line and "上限10,000円を超えています" in line


# {
#   "責務": {"test_symbol_daily_pnl": "仮想の損益を、口座と銘柄と取引日ごとに出すことを確認する"},
#   "処理": [
#     "2つの口座、2つの銘柄、2日と期間の外の取引を書いて、行と合計を調べる",
#     "CSVの値と、HTMLの銘柄ごとの合計を調べる"
#   ],
#   "引数": {"stores": "保存先", "tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_symbol_daily_pnl(stores, tmp_path):
    paper, market = stores
    crypto = {"source": "gmo_crypto", "symbol": "BTC_JPY"}
    append(
        paper,
        [
            *trade(at(0, 10), "300"),
            *trade(at(0, 11), "-100"),
            *trade(at(0, 12), "-7", version="c1", quote_tail=1, **crypto),
            *trade(at(1, 10), "40", day=FIRST + 1),
            *trade(at(0, 13), "5", account="research"),
            *trade(at(2, 10), "999", day=FIRST + 2),
        ],
    )

    rows = symbol_day_rows(paper, FIRST, FIRST + 1)

    keys = ("account", "trading_day", "source", "symbol", "count", "wins", "total_yen")
    first, second = day_text(FIRST), day_text(FIRST + 1)
    assert [tuple(row[name] for name in keys) for row in rows] == [
        ("judge", first, "gmo_crypto", "BTC_JPY", 1, 0, Decimal("-7")),
        ("judge", first, "gmo_fx", "USD_JPY", 2, 1, Decimal("200")),
        ("judge", second, "gmo_fx", "USD_JPY", 1, 1, Decimal("40")),
        ("research", first, "gmo_fx", "USD_JPY", 1, 1, Decimal("5")),
    ]
    bitcoin = rows[0]
    assert (bitcoin["market"], bitcoin["quote_tail_count"]) == ("暗号資産", 1)
    assert (bitcoin["gross_profit_yen"], bitcoin["gross_loss_yen"]) == (0, Decimal("7"))
    assert (rows[1]["market"], rows[1]["quote_tail_count"]) == ("FX", 0)
    assert (rows[1]["gross_profit_yen"], rows[1]["gross_loss_yen"]) == (300, 100)
    # 銘柄と日の合計は、口座の全体の合計と一致する
    whole = pick(trade_rows(paper, FIRST, FIRST + 1), split="account", account="judge")
    assert sum(row["total_yen"] for row in rows if row["account"] == "judge") == whole["total_yen"]

    paths = write_analysis(report_of(paper, market), tmp_path / "out")

    found = read_csv(tmp_path / "out" / "symbol_daily.csv")
    assert [row["total_yen"] for row in found] == ["-7", "200", "40", "5"]
    assert {row["区分(仮想)"] for row in found} == {"仮想"}
    page = paths[-1].read_text(encoding="utf-8")
    caption = "<caption>仮想: 取引の損益: 銘柄ごとの合計</caption>"
    table = page.split(caption)[1].split("</table>")[0]
    # 2日のjudgeのUSD_JPYは1行にまとめ、2日、3件、240円になる
    cells = ("judge", "gmo_fx", "USD_JPY", "FX", "2", "3", "2", "0", "340.00", "100.00", "240.00")
    assert "".join(f"<td>{cell}</td>" for cell in cells) in table
    assert table.count("<td>USD_JPY</td>") == 2
