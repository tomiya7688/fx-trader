"""決済日の脚の再生の検査です。合成の1分足と一時の記録だけを使います。"""

import datetime as dt
from pathlib import Path

import pytest

from fx_trader.modes.config import load_modes_config
from fx_trader.runtime import settlement_replay as sr
from fx_trader.runtime.settlement_sell import load_settlement_settings

ROOT = Path(__file__).parent.parent.parent
SETTINGS = load_settlement_settings(ROOT / "config" / "virtual_settlement.toml")
MODES = load_modes_config(ROOT / "config" / "modes.toml")
PRICES = {"USD_JPY": 150.0, "EUR_JPY": 170.0, "GBP_JPY": 200.0, "CHF_JPY": 180.0}
# 2024-01-10(水)は五十日。脚の固定値の登録日より前の日
DAY = dt.date(2024, 1, 10)
PRODUCTION = sr.Variant("production", 0.5, 1000, True, True, 100)
RESEARCH = sr.Variant("research", 0.0, 0, False, False, 1)


# {
#   "責務": {"make_bars": "仲値から返しの少し後までの合成の1分足を作る"},
#   "処理": ["返しの分から値を下げ、価格差は0.003にする"],
#   "引数": {"day": "日付", "move": "返しの分からの価格の倍率"},
#   "戻り値": {"bars": "足"}
# }
def make_bars(day: dt.date = DAY, move: float = 0.999) -> sr.Bars:
    start = sr.anchor_ms(SETTINGS, day)
    bars = {}
    for minute in range(17):
        for pair, price in PRICES.items():
            bid = round(price * (move if minute >= 15 else 1.0), 4)
            ask = round(bid + 0.003, 4)
            bars[pair, start + minute * 60_000] = ((bid,) * 4, (ask,) * 4)
    return bars


# {
#   "責務": {"run": "1日を一時の記録で再生する"},
#   "処理": ["run_replayを1日分呼ぶ"],
#   "引数": {"tmp": "一時のフォルダ", "bars": "足", "variant": "条件", "day": "日付"},
#   "戻り値": {"result": "日の結果"}
# }
def run(tmp, bars, variant=PRODUCTION, day=DAY) -> sr.DayResult:
    holidays = ("01-01", "12-25")
    return sr.run_replay(
        SETTINGS, variant, {day: bars}, [day], tmp, MODES, 0.00002, holidays, False
    )[0]


# {
#   "責務": {"test_past_day_is_entered_and_returned": "登録前の過去の決済日に建てて返す"},
#   "処理": ["建てた組、返しの理由、損益の符号を確かめる"],
#   "引数": {"tmp_path": "pytestが渡す値"},
#   "戻り値": []
# }
def test_past_day_is_entered_and_returned(tmp_path):
    result = run(tmp_path, make_bars())
    assert (result.status, result.pairs, result.stops, result.left_open) == ("entered", 4, 0, 0)
    assert {t[3] for t in result.trades.values()} == {"horizon"}
    assert result.pnl > 0


# {
#   "責務": {"test_later_values_do_not_change_the_entry": "後の値は建てる数量と建て値を変えない"},
#   "処理": ["返しの分以後と、仲値の分の高値・安値・終値を書き換えて比べる"],
#   "引数": {"tmp_path": "pytestが渡す値"},
#   "戻り値": []
# }
def test_later_values_do_not_change_the_entry(tmp_path):
    base = make_bars()
    start = sr.anchor_ms(SETTINGS, DAY)
    changed = {}
    for (pair, ts), (bid, ask) in base.items():
        if ts >= start + 900_000:
            bid, ask = (bid[0] * 1.002,) * 4, (ask[0] * 1.002,) * 4
        elif ts == start:
            bid, ask = (bid[0], 999.0, 1.0, 2.0), (ask[0], 999.0, 1.0, 2.0)
        changed[pair, ts] = (bid, ask)
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    first, second = run(tmp_path / "a", base), run(tmp_path / "b", changed)
    assert {p: t[:2] for p, t in first.trades.items()} == {
        p: t[:2] for p, t in second.trades.items()
    }
    assert first.pnl != second.pnl


# {
#   "責務": {"test_quotes_use_only_known_prices": "気配は、その時刻に分かる値だけで作る"},
#   "処理": ["高値と安値を変な値にしても、主の版の気配に現れないことを確かめる"],
#   "引数": {},
#   "戻り値": []
# }
def test_quotes_use_only_known_prices():
    start = sr.anchor_ms(SETTINGS, DAY)
    bars = {
        key: ((bid[0], 999.0, 1.0, 2.0), (ask[0], 999.0, 1.0, 2.0))
        for key, (bid, ask) in make_bars().items()
    }
    quotes = sr.day_quotes(bars, SETTINGS, DAY, PRODUCTION)
    assert all(q.bid > 100 and q.ask < 300 for q in quotes)
    assert {q.ts_ms - start for q in quotes} >= {0, 1000, 900_000, 901_000}
    assert max(q.ts_ms for q in quotes) == start + 901_000


# {
#   "責務": {"test_missing_pair_is_skipped_with_reason": "1組の足が無い日は理由つきで建てない"},
#   "処理": ["1組の仲値の分を消して確かめる"],
#   "引数": {"tmp_path": "pytestが渡す値"},
#   "戻り値": []
# }
def test_missing_pair_is_skipped_with_reason(tmp_path):
    bars = make_bars()
    del bars["CHF_JPY", sr.anchor_ms(SETTINGS, DAY)]
    result = run(tmp_path, bars)
    assert result.status == "skipped" and "CHF_JPY" in result.reason


# {
#   "責務": {"test_research_variant_matches_the_research_formula": "研究の条件は研究の式と合う"},
#   "処理": ["建て値の総額にかけた研究の式の値と損益を比べる"],
#   "引数": {"tmp_path": "pytestが渡す値"},
#   "戻り値": []
# }
def test_research_variant_matches_the_research_formula(tmp_path):
    result = run(tmp_path, make_bars(), RESEARCH)
    expected = 0.0
    for pair, price in PRICES.items():
        sold, bought = round(price, 4), round(round(price * 0.999, 4) + 0.003, 4)
        _, entry, exit_price, _ = result.trades[pair]
        assert (entry, exit_price) == pytest.approx((sold, bought))
        expected += 250_000 * ((sold / bought - 1) - 0.00004)
    assert result.pnl == pytest.approx(expected, rel=0.01)


# {
#   "責務": {"test_stop_extremes_and_holiday": "高値の版は逆指値で返し、休日は建てない"},
#   "処理": ["保有中の高値を上げた足と、FXの休日を確かめる"],
#   "引数": {"tmp_path": "pytestが渡す値"},
#   "戻り値": []
# }
def test_stop_extremes_and_holiday(tmp_path):
    bars = make_bars()
    key = ("USD_JPY", sr.anchor_ms(SETTINGS, DAY) + 5 * 60_000)
    bid, ask = bars[key]
    bars[key] = ((bid[0], 152.0, bid[2], bid[3]), (ask[0], 152.003, ask[2], ask[3]))
    variant = sr.Variant("extremes", 0.5, 1000, True, True, 100, stop_extremes=True)
    result = run(tmp_path, bars, variant)
    assert result.stops == 1 and result.pairs == 4
    christmas = dt.date(2024, 12, 25)
    holiday = run(
        tmp_path, make_bars(christmas), sr.Variant("h", 0.5, 1000, True, True, 100), christmas
    )
    assert (holiday.status, holiday.reason) == ("skipped", "FXの休日")


# {
#   "責務": {"test_later_days_are_refused": "取っておく期間の日は読まない"},
#   "処理": ["終了日と対象の日の両方で止まることを確かめる"],
#   "引数": {"tmp_path": "pytestが渡す値"},
#   "戻り値": []
# }
def test_later_days_are_refused(tmp_path):
    with pytest.raises(ValueError):
        sr.replay_days(SETTINGS, DAY, dt.date(2026, 8, 29))
    with pytest.raises(ValueError):
        sr.load_day_bars(tmp_path / "none.sqlite3", SETTINGS, [dt.date(2026, 8, 31)])


# {
#   "責務": {"test_summary_drawdown": "最大の下げは残高の山から測る"},
#   "処理": ["利益の後の連続の損を確かめる"],
#   "引数": {},
#   "戻り値": []
# }
def test_summary_drawdown():
    rows = [
        sr.DayResult(DAY, "entered", "", 4, pnl, 1.0, 0, 0, {})
        for pnl in (1000.0, -3000.0, -500.0, 200.0)
    ]
    found = sr.summarize(rows, 100_000)
    assert found["max_drawdown_jpy"] == 3500
    assert found["max_drawdown_ratio"] == pytest.approx(3500 / 101_000)
    assert (found["total_jpy"], found["worst_day_jpy"]) == (-2300, -3000)
