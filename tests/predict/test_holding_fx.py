# ruff: noqa: E501
# 持つ分と為替の口座(版1)の計算の検査。人工の列で、先読みなし・費用・単元・証拠金・同時の落ち込みを確かめる。
import datetime as dt
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fx_trader.predict.holding_fx import (
    adverse_excursion,
    adverse_window,
    buy_and_hold,
    margin_ratios,
    max_drawdown,
    month_start_indices,
    require_series,
    shortfall_summary,
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "research"))
import holding_fx_account_run as run  # noqa: E402

EPOCH = dt.date(1970, 1, 1)
FX = tomllib.loads((ROOT / "config/holding_fx_account.toml").read_text(encoding="utf-8"))["fx"]


# {"責務": {"day": "ISOの日付を日番号にする"}, "引数": {"text": "日付"}, "戻り値": "日番号"}
def day(text: str) -> int:
    return (dt.date.fromisoformat(text) - EPOCH).days


# {"責務": {"test_buy_and_hold_cost_and_cash": "寄りで単元を切り捨てて買い、期末に売りの費用を引く"}, "引数": {}, "戻り値": []}
def test_buy_and_hold_cost_and_cash():
    opens = np.array([100.0, 110.0, 120.0])
    closes = np.array([110.0, 120.0, 130.0])
    held = buy_and_hold(opens, closes, budget=1000.0, cost_side=0.01, step=3.0)
    assert held.units == 9.0
    assert held.spent == pytest.approx(900 * 1.01)
    assert held.pnl == pytest.approx([9 * 10 - 9, 9 * 10, 9 * 10 - 9 * 130 * 0.01])
    assert held.gross == pytest.approx(9 * 30)


# {"責務": {"test_buy_and_hold_fractional_and_unbought": "単元なしは全額、単元が買えない時は0"}, "引数": {}, "戻り値": []}
def test_buy_and_hold_fractional_and_unbought():
    full = buy_and_hold(np.array([100.0]), np.array([100.0]), 1000.0, 0.0, step=0.0)
    assert full.units == pytest.approx(10.0)
    none = buy_and_hold(np.array([100.0]), np.array([200.0]), 1000.0, 0.0, step=100.0)
    assert none.units == 0.0 and none.pnl.sum() == 0.0
    small = buy_and_hold(np.array([100.0]), np.array([200.0]), 1000.0, 0.0, step=1.0, minimum=20.0)
    assert small.units == 0.0


# {"責務": {"test_no_lookahead_in_holding": "後の日の価格を変えても、前の日の損益は変わらない"}, "引数": {}, "戻り値": []}
def test_no_lookahead_in_holding():
    opens = np.linspace(100, 120, 10)
    closes = opens + 1
    base = buy_and_hold(opens, closes, 1000.0, 0.001, step=1.0).pnl
    opens2, closes2 = opens.copy(), closes.copy()
    opens2[6:] *= 3
    closes2[6:] *= 0.5
    changed = buy_and_hold(opens2, closes2, 1000.0, 0.001, step=1.0).pnl
    assert changed[:6] == pytest.approx(base[:6])


# {"責務": {"test_margin_shortfall_detected": "元手と累計と当日の逆行が必要証拠金を割る日を数える"}, "引数": {}, "戻り値": []}
def test_margin_shortfall_detected():
    pnl = np.array([0.0, -30000.0, 0.0, 100000.0])
    adverse = np.array([0.0, 0.0, -1000.0, 0.0])
    required = np.array([44000.0, 0.0, 44000.0, 44000.0])
    ratio = margin_ratios(pnl, adverse, required, 70000.0, start=0)
    assert np.isinf(ratio[1])
    assert ratio[2] == pytest.approx((70000 - 30000 - 1000) / 44000)
    assert ratio[3] == pytest.approx((70000 - 30000) / 44000)
    out = shortfall_summary(pnl, adverse, required, 70000.0, [0, 2])
    assert out["初日開始の足りない日数"] == 2
    assert out["足りない開始日の数"] == 1
    assert out["最小の維持率"] == pytest.approx((70000 - 31000) / 44000)


# {"責務": {"test_margin_uses_only_past_pnl": "当日の引けの損益は当日の判定に使わない"}, "引数": {}, "戻り値": []}
def test_margin_uses_only_past_pnl():
    required = np.full(3, 44000.0)
    a = margin_ratios(np.array([0.0, 0.0, -99999.0]), np.zeros(3), required, 70000.0, 0)
    assert a == pytest.approx([70000 / 44000] * 3)


# {"責務": {"test_month_starts": "期間の初日と各月の1日を開始日にする"}, "引数": {}, "戻り値": []}
def test_month_starts():
    idx = month_start_indices(day("2012-01-04"), day("2012-03-05"))
    assert idx == [0, day("2012-02-01") - day("2012-01-04"), day("2012-03-01") - day("2012-01-04")]


# {"責務": {"test_adverse_excursion": "売りの建玉の逆行は、売値の高値の上げを負の割合にする"}, "引数": {}, "戻り値": []}
def test_adverse_excursion():
    assert adverse_excursion(100.0, np.array([100.5, 101.0, 99.0])) == pytest.approx(-0.01)
    assert adverse_excursion(100.0, np.array([99.0])) == 0.0


# {"責務": {"test_joint_drawdown": "落ち込みは合計の列で数え、重なれば足され、打ち消せば小さくなる"}, "引数": {}, "戻り値": []}
def test_joint_drawdown():
    etf = np.array([0.0, -100.0, -100.0, 300.0])
    same = np.array([0.0, -100.0, -100.0, 300.0])
    hedge = np.array([0.0, 100.0, 100.0, -50.0])
    assert max_drawdown(etf + same) == 400.0
    assert max_drawdown(etf + hedge) == 0.0


# {"責務": {"write_csvs": "R27の列の形の、人工のキャリーと決済日のCSVを書く"}, "引数": {"tmp": "作る場所", "extra": "締め切り後の行を足すか"}, "戻り値": "2つのパス"}
def write_csvs(tmp: Path, extra: bool):
    dates = [dt.date(2026, 8, 1) + dt.timedelta(days=i) for i in range(28 if not extra else 40)]
    always = [0.001] * len(dates)
    always[0] -= 0.0002
    carry = pd.DataFrame(
        {"day": [str(d) for d in dates], "MXN:always": always, "MXN:filtered": always}
    )
    events = [d for d in dates if d.day % 5 == 0]
    settle = pd.DataFrame(
        {
            "day": [(d - EPOCH).days for d in events],
            "pnl_bp": [2.0] * len(events),
        }
    )
    carry.to_csv(tmp / f"c{int(extra)}.csv", index=False)
    settle.to_csv(tmp / f"s{int(extra)}.csv", index=False)
    return tmp / f"c{int(extra)}.csv", tmp / f"s{int(extra)}.csv"


# {"責務": {"test_fx_series_ignores_rows_after_end": "2026-08-29以降の行を足しても、日の円は変わらない"}, "引数": {"tmp_path": "作業場所"}, "戻り値": []}
def test_fx_series_ignores_rows_after_end(tmp_path):
    base = tomllib.loads((ROOT / "config/stream_money_table.toml").read_text(encoding="utf-8"))
    a, b = day("2026-08-01"), day("2026-08-29")
    out = []
    for extra in (False, True):
        carry, settle = write_csvs(tmp_path, extra)
        out.append(run.fx_yen(base, FX, carry, settle, "main", a, b))
    assert out[0] == pytest.approx(out[1])


# {"責務": {"test_judge_gates": "4条件の全部を満たす時だけ通る"}, "引数": {}, "戻り値": []}
def test_judge_gates():
    ok = {
        "維持率の最小": 1.2,
        "主": {"A": 100.0, "B": 110.0},
        "辛い": {"A": 50.0, "B": 60.0},
        "効率": {"A": 1.0, "B": 1.1},
        "半分": 0.001,
    }
    assert all(run.gates([ok], ok, 0.01).values())
    bad = ok | {"維持率の最小": 0.9, "辛い": {"A": 60.0, "B": 60.0}, "半分": 0.01}
    out = run.gates([ok, bad], bad | {"効率": {"A": 1.0, "B": 0.9}}, 0.01)
    assert out == {"G1": False, "G2": False, "G3": False, "G4": False}


# {"責務": {"test_measure_unbought": "単元が買えず全部0の列でも、指標は0で返る"}, "引数": {}, "戻り値": []}
def test_measure_unbought():
    out = run.measure(np.zeros(10), {"judge": {"paths": 10, "seed": 1}})
    assert out["合計の円"] == 0.0 and out["年の円÷最大の落ち込み"] is None


# {"責務": {"test_window_requires_every_minute": "15分の足が1本でも欠けるか、片側が無ければ測定不能で止まる"}, "引数": {}, "戻り値": []}
def test_window_requires_every_minute():
    full = [(i * 60_000, 100.0, 100.5) for i in range(15)]
    assert adverse_window(full, full, 0, 15) == pytest.approx(-0.005)
    for bid, ask in ((full[1:], full), (full, full[:7] + full[8:]), (full, [])):
        with pytest.raises(ValueError, match="測定不能"):
            adverse_window(bid, ask, 0, 15)


# {"責務": {"test_missing_series_stops": "価格の系列が無い・期間を覆わない時は、単元が買えない扱いにせず止まる"}, "引数": {}, "戻り値": []}
def test_missing_series_stops():
    require_series("x", np.array([101, 150, 195]), 100, 200)
    for days in ([], [150, 195], [101, 150]):
        with pytest.raises(ValueError, match="価格の系列"):
            require_series("x", np.array(days, dtype=np.int64), 100, 200)


# {"責務": {"test_etf_leg_stops_without_prices_but_keeps_unbought": "足が無ければ停止し、買えないだけなら0の損益"}, "引数": {"monkeypatch": "差し替え"}, "戻り値": []}
def test_etf_leg_stops_without_prices_but_keeps_unbought(monkeypatch):
    cfg = tomllib.loads((ROOT / "config/holding_fx_account.toml").read_text(encoding="utf-8"))
    a, b = day("2026-08-01"), day("2026-08-29")
    dates = [str(EPOCH + dt.timedelta(days=n)) for n in range(a, b)]
    price = np.full(len(dates), 5000.0)
    monkeypatch.setattr(run.acc, "load_yahoo_daily", lambda *x: ([], price[:0], price[:0]))
    with pytest.raises(ValueError, match="価格の系列"):
        run.etf_leg(cfg, Path("."), "real", 30000, a, a, b, {})
    monkeypatch.setattr(run.acc, "load_yahoo_daily", lambda *x: (dates, price, price))
    yen, info = run.etf_leg(cfg, Path("."), "real", 30000, a, a, b, {})
    assert info["数量"] == 0.0 and not yen.any()


# {"責務": {"test_crypto_leg_stops_without_one_symbol": "片方の銘柄の足が無い時は、もう片方だけで測らない"}, "引数": {"monkeypatch": "差し替え"}, "戻り値": []}
def test_crypto_leg_stops_without_one_symbol(monkeypatch):
    cfg = tomllib.loads((ROOT / "config/holding_fx_account.toml").read_text(encoding="utf-8"))
    a, b = day("2026-08-01"), day("2026-08-29")
    days = np.arange(a, b)
    price = np.full(len(days), 1000.0)

    def fake(symbol, *x):
        if symbol == "ETH":
            return days[:0], price[:0], price[:0]
        return days, price, price

    monkeypatch.setattr(run.acc, "crypto_daily", fake)
    with pytest.raises(ValueError, match="価格の系列"):
        run.crypto_leg(cfg, Path("."), 30000, a, a, b, {})


# {"責務": {"test_fx_notional_matches_leverage": "倍率と建玉額が食い違う設定は停止する"}, "引数": {"tmp_path": "作業場所"}, "戻り値": []}
def test_fx_notional_matches_leverage(tmp_path):
    cfg = tomllib.loads((ROOT / "config/holding_fx_account.toml").read_text(encoding="utf-8"))
    base = tomllib.loads((ROOT / "config/stream_money_table.toml").read_text(encoding="utf-8"))
    a, b = day("2026-08-01"), day("2026-08-29")
    carry, settle = write_csvs(tmp_path, False)
    bad = cfg["fx"] | {"settlement_notional_jpy": 500000}
    with pytest.raises(ValueError, match="建玉"):
        run.fx_yen(base, bad, carry, settle, "main", a, b)


# {"責務": {"test_rows_after_end_are_dropped_before_recovery": "締め切り後の、持ち高を復元できない行があっても止まらない"}, "引数": {"tmp_path": "作業場所"}, "戻り値": []}
def test_rows_after_end_are_dropped_before_recovery(tmp_path):
    cfg = tomllib.loads((ROOT / "config/holding_fx_account.toml").read_text(encoding="utf-8"))
    base = tomllib.loads((ROOT / "config/stream_money_table.toml").read_text(encoding="utf-8"))
    carry, settle = write_csvs(tmp_path, False)
    d = pd.read_csv(carry)
    d.loc[len(d)] = ["2026-08-29", -0.0002, -0.0002]
    d.to_csv(carry, index=False)
    a, b = day("2026-08-01"), day("2026-08-29")
    assert run.fx_yen(base, cfg["fx"], carry, settle, "main", a, b).any()


# {"責務": {"test_input_hashes_cover_configs_and_rows": "読んだ設定と行の内容がハッシュに入り、値の修正で変わる"}, "引数": {}, "戻り値": []}
def test_input_hashes_cover_configs_and_rows():
    names = {p.name for p in run.CONFIG_INPUTS}
    assert names == {
        "accumulate.toml",
        "scoreboard.toml",
        "equity_splits.json",
        "trend_venue.toml",
        "stream_money_table.toml",
    }
    assert run.rows_sha([(1, 2.0)]) != run.rows_sha([(1, 2.5)])
