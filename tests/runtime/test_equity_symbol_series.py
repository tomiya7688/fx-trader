# ruff: noqa: E501  (JSON風コメントは日本語の長い文を含むため、行の長さの検査を外す)
"""株の銘柄ごとの日次の円の列のテスト: 後の日の変更で前の日の列が変わらないこと、保留期間を読まないこと、買えない銘柄を理由つきで判定できないとすること、為替の列と同じCSVで読めることを確かめます。

合成データと一時フォルダだけを使います。実データは読みません。
"""

import sqlite3
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from fx_trader.modes.criteria import version_id
from fx_trader.predict.equity_symbol_series import (
    CUTOFF_DAY,
    STATUS_OK,
    STATUS_UNJUDGED,
    day_to_iso,
    load_bars,
    symbol_series,
    to_day_number,
    write_rows_csv,
)
from fx_trader.predict.trend_duration import TrendConfig
from fx_trader.predict.trend_equity_trade import SymbolBars

JP_MARKET = {
    "fee_per_side": 0.0005,
    "fx_per_side": 0.0,
    "spread_rate": 0.0003,
    "lot": 100,
    "currency": "JPY",
}
TV = {"min_ref": 30, "block_days": 20, "alpha": 0.05, "K": 6}
TCFG = TrendConfig(lag=20, scale_window=60, horizon=10, rho=0.5, band=0.25, min_ref=30, cap=200)
POT = 100_000.0
N = 400
CUT = 300


# {
#   "責務": {"_bars": "合成の日足を作る。ランダムウォークで、寄値と終値を持つ"},
#   "処理": [
#     "日の番号を連続で作り、乱数の種を固定して終値を作る",
#     "寄値は前日の終値の近くにし、値幅を付ける"
#   ],
#   "引数": {"seed": "乱数の種", "price": "初日の価格", "n": "日数", "day0": "初日の日の番号"},
#   "戻り値": {"bars": "SymbolBars"}
# }
def _bars(seed: int, price: float = 1000.0, n: int = N, day0: int = 20000) -> SymbolBars:
    rng = np.random.default_rng(seed)
    steps = rng.normal(0.0005, 0.01, n)
    closes = price * np.exp(np.cumsum(steps))
    opens = np.concatenate([[price], closes[:-1]]) * (1 + rng.normal(0, 0.002, n))
    return SymbolBars(days=np.arange(day0, day0 + n, dtype=np.int64), opens=opens, closes=closes)


# {
#   "責務": {"_bundle": "2銘柄の合成データを、銘柄の辞書にする"},
#   "処理": ["銘柄ごとに _bars を作って辞書にする"],
#   "引数": {"seeds": "銘柄 → 乱数の種"},
#   "戻り値": {"bars": "銘柄 → SymbolBars"}
# }
def _bundle(seeds: dict[str, int], price: float = 1000.0) -> dict[str, SymbolBars]:
    return {s: _bars(seed, price=price) for s, seed in seeds.items()}


# {
#   "責務": {"_run": "合成データで、銘柄ごとの列を作る(為替は使わない円建て)"},
#   "処理": ["symbol_series を、円建ての市場の設定と元手10万円で呼ぶ"],
#   "引数": {"bars": "銘柄 → SymbolBars", "unresolved": "単位が未確認の銘柄", "pot": "元手(円)"},
#   "戻り値": {"out": "銘柄 → SymbolSeries"}
# }
def _run(bars, unresolved=None, pot=POT):
    return symbol_series(
        JP_MARKET,
        bars,
        lambda days: np.ones(len(days)),
        TCFG,
        TV,
        pot,
        split_events=None,
        split_unresolved=unresolved,
    )


# {
#   "責務": {"test_future_bars_do_not_change_earlier_rows": "後の日の値を大きく変えても、CUT より前の日の列は変わらない"},
#   "処理": ["元の列と、CUT より後の値を変えた列を作る", "CUT より前の日付の行が完全に一致することを確かめる"],
#   "引数": [],
#   "戻り値": []
# }
def test_future_bars_do_not_change_earlier_rows():
    bars = _bundle({"AAA": 1, "BBB": 2})
    base = _run(bars)
    changed = {}
    for s, b in bars.items():
        closes = b.closes.copy()
        opens = b.opens.copy()
        closes[CUT:] *= 3.0
        opens[CUT:] *= 0.4
        changed[s] = SymbolBars(days=b.days, opens=opens, closes=closes)
    after = _run(changed)
    cut_day = day_to_iso(int(bars["AAA"].days[CUT]))
    for s in bars:
        a, b_ = base[s], after[s]
        assert a.status == b_.status
        if a.status != "ok":
            continue
        n_before = a.days.index(cut_day)
        assert a.days[:n_before] == b_.days[:n_before]
        assert np.array_equal(a.yen[:n_before], b_.yen[:n_before])


# {
#   "責務": {"test_truncated_future_keeps_earlier_rows": "後の日を切り捨てた列でも、CUT より前の日の値は変わらない"},
#   "処理": ["CUT までの列で作った結果と、全期間の結果の CUT より前が一致することを確かめる"],
#   "引数": [],
#   "戻り値": []
# }
def test_truncated_future_keeps_earlier_rows():
    bars = _bundle({"AAA": 1, "BBB": 2})
    full = _run(bars)
    cut = {
        s: SymbolBars(days=b.days[:CUT], opens=b.opens[:CUT], closes=b.closes[:CUT])
        for s, b in bars.items()
    }
    short = _run(cut)
    for s in bars:
        if full[s].status != "ok" or short[s].status != "ok":
            continue
        m = len(short[s].days)
        assert full[s].days[:m] == short[s].days
        assert np.array_equal(full[s].yen[:m], short[s].yen)


# {
#   "責務": {"test_unresolved_split_is_not_judged": "単位が未確認の銘柄は、空の列ではなく理由つきで判定できないにする"},
#   "処理": ["未確認の銘柄を入れて作り、状態と理由と空の列を確かめる"],
#   "引数": [],
#   "戻り値": []
# }
def test_unresolved_split_is_not_judged():
    bars = _bundle({"AAA": 1, "BBB": 2})
    out = _run(bars, unresolved=["AAA"])
    assert out["AAA"].status == "判定できない"
    assert "分割" in out["AAA"].reason
    assert out["AAA"].days == () and len(out["AAA"].yen) == 0
    assert out["BBB"].status == "ok"


# {
#   "責務": {"test_unaffordable_unit_is_not_judged": "1単元の代金が元手を超える銘柄は、理由つきで判定できないにする"},
#   "処理": ["寄値が非常に高い銘柄を作り、単元が買えない理由になることを確かめる"],
#   "引数": [],
#   "戻り値": []
# }
def test_unaffordable_unit_is_not_judged():
    bars = {"EXP": _bars(3, price=5_000_000.0)}
    out = _run(bars, pot=POT)
    assert out["EXP"].status == "判定できない"
    assert "単元が買えない" in out["EXP"].reason


# {
#   "責務": {"test_rows_are_consecutive_days": "列は市場の日の軸の開始から最後まで、日付が昇順で1日ずつ並ぶ"},
#   "処理": ["行の数と日付の並びを確かめ、取引のない日が0円であることを確かめる"],
#   "引数": [],
#   "戻り値": []
# }
def test_rows_are_consecutive_days():
    bars = _bundle({"AAA": 1, "BBB": 2})
    out = _run(bars)
    s = out["AAA"]
    assert s.status == "ok"
    assert len(s.days) == len(s.yen) > 0
    assert list(s.days) == sorted(s.days)
    assert len(set(s.days)) == len(s.days)
    assert (
        date.fromisoformat(s.days[-1]).toordinal() - date.fromisoformat(s.days[0]).toordinal()
        == len(s.days) - 1
    )


# {
#   "責務": {"test_csv_round_trip_reads_as_fx_series": "書いたCSVを、為替の列の読み手(promotion_register.read_series)でそのまま読める"},
#   "処理": ["一時フォルダにCSVを書き、read_series で読み直して日の番号と円を確かめる"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_csv_round_trip_reads_as_fx_series(tmp_path: Path):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "promotion_register",
        Path(__file__).resolve().parents[2] / "scripts" / "ops" / "promotion_register.py",
    )
    reg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reg)
    out = _run(_bundle({"AAA": 1, "BBB": 2}))["AAA"]
    path = tmp_path / "aaa.csv"
    write_rows_csv(path, out.days, out.yen)
    rows = reg.read_series(path)
    assert len(rows) == len(out.yen)
    assert rows[0][0] == to_day_number(out.days[0])
    assert rows[-1][1] == pytest.approx(float(out.yen[-1]))


# {
#   "責務": {"test_load_bars_excludes_holdout": "読み取りは保留期間の始め(2026-08-29)より前だけで、設定の終わりが保留期間より後なら拒否する"},
#   "処理": [
#     "一時のsqliteに、保留期間の前後の日足を入れる",
#     "読んだ結果に保留期間の日が無いことを確かめる",
#     "終わりが保留期間より後なら ValueError になることを確かめる"
#   ],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_load_bars_excludes_holdout(tmp_path: Path):
    db = tmp_path / "yahoo.sqlite3"
    con = sqlite3.connect(db)
    con.execute(
        "CREATE TABLE bars (source TEXT, symbol TEXT, timeframe TEXT, price_type TEXT, start_ms INTEGER, open REAL, close REAL)"
    )
    ms = lambda d: int(np.datetime64(d, "ms").astype(np.int64))  # noqa: E731
    rows = [
        ("yahoo_1d", "AAA", "1m", "trade", ms("2026-08-27"), 10.0, 11.0),
        ("yahoo_1d", "AAA", "1m", "trade", ms("2026-08-28"), 12.0, 13.0),
        ("yahoo_1d", "AAA", "1m", "trade", ms("2026-08-31"), 999.0, 999.0),
    ]
    con.executemany("INSERT INTO bars VALUES (?,?,?,?,?,?,?)", rows)
    con.commit()
    con.close()
    bars = load_bars(db, "AAA", "2026-08-01", CUTOFF_DAY)
    assert len(bars.days) == 2
    assert 999.0 not in set(bars.closes.tolist())
    with pytest.raises(ValueError):
        load_bars(db, "AAA", "2026-08-01", "2026-09-01")


# {
#   "責務": {"test_version_id_is_stable_per_content": "版IDは設計の内容だけで決まり、銘柄が違えば別になる"},
#   "処理": ["同じ内容で2回計算して一致を確かめ、銘柄を変えると違うことを確かめる"],
#   "引数": [],
#   "戻り値": []
# }
def test_version_id_is_stable_per_content():
    design = {"symbol": "1321.T", "section": "trade_equity_daily", "version": 1}
    assert version_id(design) == version_id(dict(design))
    assert version_id(design) != version_id({**design, "symbol": "1306.T"})


# {
#   "責務": {"test_unit_factor_reaches_symbol_series": "調整の倍率が銘柄の最小数量に届き、倍率1では結果が変わらないことを確かめる"},
#   "処理": [
#     "倍率100の銘柄を symbol_series に渡し、1単元が元手を超えて判定できないになることを確かめる",
#     "倍率1.0を渡した列が、倍率を渡さない列と全日一致することを確かめる"
#   ],
#   "引数": [],
#   "戻り値": []
# }
def test_unit_factor_reaches_symbol_series():
    bars = _bundle({"AAA": 1})
    tv_factor = symbol_series(
        JP_MARKET,
        bars,
        lambda days: np.ones(len(days)),
        TCFG,
        TV,
        POT,
        split_events=None,
        split_unresolved=None,
        unit_factors={"AAA": 100.0},
    )
    assert tv_factor["AAA"].status == STATUS_UNJUDGED
    plain = _run(bars)
    unit_one = symbol_series(
        JP_MARKET,
        bars,
        lambda days: np.ones(len(days)),
        TCFG,
        TV,
        POT,
        split_events=None,
        split_unresolved=None,
        unit_factors={"AAA": 1.0},
    )
    assert np.array_equal(plain["AAA"].yen, unit_one["AAA"].yen)


# {
#   "責務": {"test_lot_overrides_reach_symbol_series": "単元の上書きが symbol_series に届き、倍率との二重掛けにならないことを確かめる"},
#   "処理": ["上書き1口・倍率100の銘柄の列を、倍率も上書きも無い市場の単元100株の列と比べる", "両者が全日一致し、判定が可能であることを確かめる"],
#   "引数": [],
#   "戻り値": []
# }
def test_lot_overrides_reach_symbol_series():
    bars = _bundle({"AAA": 1})
    plain = _run(bars)
    with_override = symbol_series(
        JP_MARKET,
        bars,
        lambda days: np.ones(len(days)),
        TCFG,
        TV,
        POT,
        split_events=None,
        split_unresolved=None,
        unit_factors={"AAA": 100.0},
        lot_overrides={"AAA": 1.0},
    )
    assert with_override["AAA"].status == STATUS_OK
    assert np.array_equal(plain["AAA"].yen, with_override["AAA"].yen)
