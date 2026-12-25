"""株・ETFの保有日数版(scripts/research/equity_holding_run.py)の検査。

確かめること: 後ろの行を書き換えても前の予想と荒さが変わらないこと(未来を使わない)、
同じ銘柄で建玉が重ならないこと、現金を超えて建てないこと、H=1で版1の予想と一致すること、
結果の表がJSONに書けること。
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

_RESEARCH = Path(__file__).resolve().parents[2] / "scripts" / "research"
sys.path.insert(0, str(_RESEARCH))
_SPEC = importlib.util.spec_from_file_location(
    "equity_holding_run", _RESEARCH / "equity_holding_run.py"
)
ehr = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ehr)
edr = ehr.edr

JP = {
    "currency": "JPY",
    "lot": 1,
    "fee_per_side": 0.0005,
    "fx_per_side": 0.0,
    "spread_rate": 0.0003,
}
NO_FX = ([], np.array([]))


# {"責務": "同じ入力の乱数の系列を作る", "処理": "固定の種で、寄値と終値の長さnの系列を作る", "引数": {"n": "日数", "seed": "乱数の種"}, "戻り値": "(寄値, 終値)"}
def _series(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    closes = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    opens = closes * np.exp(rng.normal(0, 0.005, n))
    return opens, closes


# {"責務": "保有日数版の予想と荒さを、1銘柄分作る", "処理": "特徴・目的・荒さを作り、歩進の予想を出す", "引数": {"opens": "寄値", "closes": "終値", "hold": "保有日数"}, "戻り値": "(特徴, 目的, 荒さ, 予想)"}
def _model(opens: np.ndarray, closes: np.ndarray, hold: int):
    features, y, magnitude = ehr.build_holding_features(opens, closes, hold)
    prob = ehr.walk_forward_holding(features, y, hold, train_days=730, block_days=90)
    return features, y, magnitude, prob


# {"責務": "後ろの行を書き換えても前の予想と荒さが変わらないことを確かめる", "処理": "k+1以降の寄値と終値を変え、k以前の特徴・荒さ・予想がNaNも含めて同じことを比べる", "引数": [], "戻り値": []}
def test_predictions_do_not_use_future_rows():
    n, k = 1100, 900
    opens, closes = _series(n, 3)
    for hold in (5, 20):
        _, _, magnitude, prob = _model(opens, closes, hold)
        changed_o, changed_c = opens.copy(), closes.copy()
        changed_o[k + 1 :] *= 0.7
        changed_c[k + 1 :] *= 1.3
        _, _, magnitude2, prob2 = _model(changed_o, changed_c, hold)
        assert not np.isnan(prob[k])
        np.testing.assert_array_equal(prob[: k + 1], prob2[: k + 1])
        np.testing.assert_array_equal(magnitude[: k + 1], magnitude2[: k + 1])


# {"責務": "H=1の保有日数版が版1の歩進の予想と一致することを確かめる", "処理": "版1と同じ特徴で、目的と学習の行が同じ予想になることを比べる", "引数": [], "戻り値": []}
def test_hold_one_matches_version_one_walk_forward():
    n = 1000
    opens, closes = _series(n, 4)
    features, trade_ret, _ = edr.build_features(opens, closes)
    v1 = edr.walk_forward(features, trade_ret, train_days=730, block_days=90)
    _, _, _, prob1 = _model(opens, closes, 1)
    np.testing.assert_allclose(prob1[: n - 1], v1[: n - 1], rtol=1e-12, equal_nan=True)


# {"責務": "同じ銘柄の建玉が重ならず、現金を超えないことを確かめる", "処理": "常に買う設定で2銘柄を動かし、同じ銘柄の次の建ては前の決済以降で、同時の建値の合計が元手以下であることを見る", "引数": [], "戻り値": []}
def test_no_overlap_in_same_symbol_and_cash_is_bounded():
    market = {**JP, "currency": "JPY"}
    n, hold, capital = 120, 5, 100_000.0
    series = {}
    for name, seed in (("AAA", 5), ("BBB", 6)):
        opens, closes = _series(n, seed)
        days = [f"d{i:03d}" for i in range(n)]
        prob = np.full(n, 0.9)
        magnitude = np.full(n, 0.05)
        series[name] = {
            "days": days,
            "open": opens,
            "lot": np.full(len(opens), 1.0),
            "close": closes,
            "prob": prob,
            "magnitude": magnitude,
            "test_set": set(range(n)),
        }
    result = ehr.simulate_market(market, series, capital, hold, "all", NO_FX, 0.0013)
    trades = result["trades"]
    assert trades, "建てた取引が無い"
    for name in ("AAA", "BBB"):
        mine = sorted((x for x in trades if x["銘柄"] == name), key=lambda x: x["建てた日"])
        for prev, nxt in zip(mine, mine[1:], strict=False):
            assert nxt["建てた日"] >= prev["決済の日"]
    # 日dの建ての時点の現金は、元手に決済済みの損益を足したもの。建玉の金額の合計がそれを超えないこと
    for trade in trades:
        d = trade["建てた日"]
        held = [x["建値の円"] for x in trades if x["建てた日"] <= d < x["決済の日"]]
        settled = [x["費用の後の円"] for x in trades if x["決済の日"] <= d]
        assert sum(held) <= capital + sum(settled) + 1e-6


# {"責務": "建てた日が約定の日(翌日)であり、シグナル日を別の項目で残すことを確かめる", "処理": "常に買う設定で取引を作り、建てた日が同じ銘柄のシグナル日の次の日で、その寄値で買っていることを見る", "引数": [], "戻り値": []}
def test_entry_day_is_next_day_and_signal_day_is_kept():
    market = JP
    n, hold = 60, 5
    opens, closes = _series(n, 9)
    days = [f"d{i:03d}" for i in range(n)]
    series = {
        "AAA": {
            "days": days,
            "open": opens,
            "lot": np.full(len(opens), 1.0),
            "close": closes,
            "prob": np.full(n, 0.9),
            "magnitude": np.full(n, 0.05),
            "test_set": set(range(n)),
        }
    }
    result = ehr.simulate_market(market, series, 100_000.0, hold, "all", NO_FX, 0.0013)
    assert result["trades"], "建てた取引が無い"
    for trade in result["trades"]:
        k = days.index(trade["シグナル日"])
        assert trade["建てた日"] == days[k + 1]
        assert trade["決済の日"] == days[k + hold]


# {"責務": "検証の日が1つも無いときに例外にならず、空の結果になることを確かめる", "処理": "test_setを空にして動かし、取引と検証の日が空で、判定の処理が「検証の日がありません」を返すことを見る", "引数": [], "戻り値": []}
def test_no_test_days_returns_empty_result():
    market = JP
    n, hold = 40, 5
    opens, closes = _series(n, 10)
    days = [f"d{i:03d}" for i in range(n)]
    series = {
        "AAA": {
            "days": days,
            "open": opens,
            "lot": np.full(len(opens), 1.0),
            "close": closes,
            "prob": np.full(n, 0.9),
            "magnitude": np.full(n, 0.05),
            "test_set": set(),
        }
    }
    result = ehr.simulate_market(market, series, 100_000.0, hold, "signal", NO_FX, 0.0013)
    assert result == {"settle": {}, "trades": [], "unaffordable": 0, "axis": []}
    cfg = {"block_len_days": 20, "bootstrap_n": 50, "bootstrap_seed": 1}
    summary = ehr.summarize_holding(result, result, 100_000.0, "2026-08-29", cfg)
    assert summary == {"判定": "比べられません: 検証の日がありません"}


# {"責務": "決済の日が系列の中にあり、系列の外の日を使わないことを確かめる", "処理": "建てた取引の決済日が系列の日付の中にあり、系列の末尾を越えないことを見る", "引数": [], "戻り値": []}
def test_exit_days_stay_inside_series():
    market = JP
    n, hold = 60, 20
    opens, closes = _series(n, 7)
    days = [f"d{i:03d}" for i in range(n)]
    series = {
        "AAA": {
            "days": days,
            "open": opens,
            "lot": np.full(len(opens), 1.0),
            "close": closes,
            "prob": np.full(n, 0.9),
            "magnitude": np.full(n, 0.05),
            "test_set": set(range(n)),
        }
    }
    result = ehr.simulate_market(market, series, 100_000.0, hold, "signal", NO_FX, 0.0013)
    assert result["trades"], "建てた取引が無い"
    for trade in result["trades"]:
        assert trade["決済の日"] in days
        assert trade["決済の日"] <= days[-1]


# {"責務": "結果の表がJSONに書けることを確かめる", "処理": "合成の結果を要約し、json.dumpsが例外なく通ることを見る", "引数": [], "戻り値": []}
def test_summary_is_json_serializable():
    market = JP
    n, hold = 60, 5
    opens, closes = _series(n, 8)
    days = [f"d{i:03d}" for i in range(n)]
    series = {
        "AAA": {
            "days": days,
            "open": opens,
            "lot": np.full(len(opens), 1.0),
            "close": closes,
            "prob": np.full(n, 0.9),
            "magnitude": np.full(n, 0.05),
            "test_set": set(range(n)),
        }
    }
    signal = ehr.simulate_market(market, series, 100_000.0, hold, "signal", NO_FX, 0.0013)
    base = ehr.simulate_market(market, series, 100_000.0, hold, "all", NO_FX, 0.0013)
    cfg = {"block_len_days": 20, "bootstrap_n": 50, "bootstrap_seed": 1}
    summary = ehr.summarize_holding(signal, base, 100_000.0, "2026-08-29", cfg)
    text = json.dumps(summary, ensure_ascii=False)
    assert "判定" in json.loads(text)
