# {
#   "責務": {"test_diagnose_capitulation": "急落後の反発(capitulation_pool)を合成データで検査する"},
#   "補足": ["data/とネットワークは使いません。反発を埋め込むと検出し、無ければ優位なしと出ます"]
# }
from dataclasses import replace

import numpy as np
from diagnose_data import DAY_MS, FAST, year_start_ms

from fx_trader.models import MINUTE_MS
from fx_trader.predict.diagnose import diagnose
from fx_trader.predict.diagnose_capitulation import (
    CAP_SYMBOLS,
    FEATURE_NAMES,
    capitulation_features,
)
from fx_trader.predict.diagnose_frame import Frame
from fx_trader.predict.diagnose_methods import (
    CAPITULATION,
    DEFAULT_METHODS,
    NEW_METHODS,
    default_registry,
    resolve_names,
)
from fx_trader.predict.series import Series

STEP = 15
HORIZON = 60


# {
#   "責務": {"_series": "1分のランダムウォーク。rebound=Trueなら、急落の後に反発を埋め込む"},
#   "処理": ["1分の動きは標準偏差5bp", "1日に約1回、15分で-60bpの急落の後、60分で+40bp戻す"],
#   "引数": {"seed": "乱数の種", "days": "日数", "rebound": "反発を埋め込むか"},
#   "戻り値": {"series": "1分足"}
# }
def _series(seed: int, days: int, rebound: bool) -> Series:
    rng = np.random.default_rng(seed)
    size = days * 1440
    move = rng.standard_normal(size) * 5.0
    if rebound:
        for start in rng.integers(1500, size - 200, days):
            move[start : start + 15] -= 4.0
            move[start + 15 : start + 75] += 40.0 / 60.0
    close = 100.0 * np.exp(np.cumsum(move) / 1e4)
    ts = year_start_ms(2020) + np.arange(size) * MINUTE_MS
    open_ = np.r_[close[0], close[:-1]]
    return Series(ts, open_, close * 1.0001, close * 0.9999, close, np.full(size, 0.01))


# {
#   "責務": {"_frame": "1分足から、予測の間隔の行を作る(特徴は使わないので1列だけ)"},
#   "引数": {"name": "銘柄", "series": "1分足", "peers": "他の銘柄の行"},
#   "戻り値": {"frame": "行"}
# }
def _frame(name: str, series: Series, peers=None) -> Frame:
    pos = np.flatnonzero((series.ts_ms + MINUTE_MS) % (STEP * MINUTE_MS) == 0)
    pos = pos[(pos >= 3 * 1440) & (pos < len(series.ts_ms) - HORIZON)]
    ts = series.ts_ms[pos] + MINUTE_MS
    ret = np.log(series.close[pos + HORIZON] / series.close[pos]) * 1e4
    return Frame.make(
        ts, ("x",), np.zeros((len(pos), 1)), ret, np.full(len(pos), 2.0),
        ts + HORIZON * MINUTE_MS, horizon_min=HORIZON, step_min=STEP,
        pos=pos, series=series, symbol=name, peers=peers,
    )  # fmt: skip


# {
#   "責務": {"_pool": "4銘柄の行を作り、対象の銘柄の行に他の銘柄を持たせて返す"},
#   "引数": {"target": "銘柄", "rebound": "反発を埋め込むか", "seed": "乱数の種", "days": "日数"},
#   "戻り値": {"frame": "対象の行"}
# }
def _pool(target: str, rebound: bool, seed: int = 0, days: int = 731) -> Frame:
    frames = {
        name: _frame(name, _series(seed * 10 + number, days, rebound))
        for number, name in enumerate(CAP_SYMBOLS)
    }
    peers = {name: item for name, item in frames.items() if name != target}
    return _frame(target, frames[target].series, peers)


# {"責務": {"test_registered": "手法は登録され、--methodsで指定できる。既存の一覧は変えない"}}
def test_registered_but_not_default():
    assert CAPITULATION == "capitulation_pool"
    assert CAPITULATION in default_registry().names()
    assert CAPITULATION not in (*DEFAULT_METHODS, *NEW_METHODS)
    assert resolve_names((CAPITULATION,)) == [CAPITULATION]


# {"責務": {"test_unavailable": "銘柄名、BTCの足、対象の銘柄が欠けた行では、理由つきで飛ばす"}}
def test_skipped_without_symbol_or_btc():
    frame = _pool("XRP", True, days=5)
    for broken, text in (
        (_frame("XRP", frame.series), "BTC"),
        (_frame("DOGE", frame.series, frame.peers), "DOGE"),
    ):
        _, skipped = default_registry().build(broken, [CAPITULATION])
        assert text in skipped[CAPITULATION]
    nameless = Frame.make(
        frame.ts_ms, ("x",), frame.matrix, frame.ret_bp, frame.cost_bp, frame.avail_ms,
        horizon_min=HORIZON, step_min=STEP, series=frame.series, pos=frame.pos, peers=frame.peers,
    )  # fmt: skip
    assert CAPITULATION in default_registry().build(nameless, [CAPITULATION])[1]


# {"責務": {"test_no_lookahead": "特徴は、行の時刻より後の足を変えても変わらない"}}
def test_features_do_not_read_the_future():
    own, lead = _series(1, 6, False), _series(2, 6, False)
    ts = own.ts_ms[np.arange(1499, 6 * 1440 - 100, 15)] + MINUTE_MS
    ts = ts[ts % (5 * MINUTE_MS) == 0]
    base = capitulation_features(own, lead, ts)
    cut = len(ts) // 2
    # 中ほどの行の時刻より後の足を壊しても、その行以前の特徴は同じ
    stop = int(np.searchsorted(own.ts_ms, ts[cut] - MINUTE_MS, side="right"))
    broken = [a.copy() for a in (own.ts_ms, own.open, own.high, own.low, own.close, own.spread)]
    for values in broken[1:5]:
        values[stop:] *= 1.5
    again = capitulation_features(Series(*broken), Series(*broken), ts[: cut + 1])
    same_lead = capitulation_features(
        Series(*broken), lead, ts[: cut + 1]
    )  # 自分の足だけ壊しても、BTCの足は同じ
    assert base.shape[1] == len(FEATURE_NAMES)
    own_cols = [i for i, n in enumerate(FEATURE_NAMES) if not n.startswith("m_z")]
    np.testing.assert_allclose(same_lead[:, own_cols], base[: cut + 1, own_cols], equal_nan=True)
    assert np.isfinite(again).any()


# {"責務": {"test_detect": "急落の後の反発を埋め込むと、上位の自信で正解率と費用後の損益が出る"}}
def test_detects_rebound_after_drop():
    frame = _pool("ETH", True)
    result = diagnose(
        frame, methods=[CAPITULATION], stages=("decile",),
        options=replace(FAST, shares=(0.02, 0.1)), registry=default_registry(),
    )  # fmt: skip
    row = result["decile"]["methods"][CAPITULATION]
    assert row["accuracy"] is not None and row["accuracy"] > 0.5
    top = row["edges"]["0.02"]
    assert top["hit"] > 0.55 and top["net_bp"] > 3.0 and top["edge"]
    # 較正: 上げ確率が高い区間ほど、実際の上げ率が高い
    rates = [d["up_rate"] for d in row["deciles"] if d["up_rate"] is not None]
    assert rates[-1] > rates[0] + 0.02


# {"責務": {"test_no_false_positive": "反発のない乱数では、どの種でも優位なしになる"}}
def test_no_edge_in_noise():
    for seed in (1, 2):
        frame = _pool("XRP", False, seed=seed)
        result = diagnose(
            frame, methods=[CAPITULATION], stages=("decile",), options=FAST,
            registry=default_registry(),
        )  # fmt: skip
        row = result["decile"]["methods"][CAPITULATION]
        assert not result["decile"]["edge"]
        assert abs(row["accuracy"] - 0.5) < 0.03
        assert all(not edge["edge"] for edge in row["edges"].values())


# {"責務": {"test_gate": "直前の1日に取引のない5分がある行は、特徴をnanにする(参照実装の行の条件)"}}
def test_rows_after_an_empty_five_minutes_are_dropped_for_a_day():
    own, lead = _series(7, 8, False), _series(8, 8, False)
    gap = 4 * 1440 + 600
    flat = own.close.copy()
    flat[gap : gap + 10] = flat[gap - 1]
    high, low = own.high.copy(), own.low.copy()
    high[gap : gap + 10] = low[gap : gap + 10] = flat[gap : gap + 10]
    broken = Series(own.ts_ms, np.r_[flat[0], flat[:-1]], high, low, flat, own.spread)
    ts = own.ts_ms[np.arange(3 * 1440 + 4, 8 * 1440 - 10, 15)] + MINUTE_MS
    ts = ts[ts % (5 * MINUTE_MS) == 0]
    table = capitulation_features(broken, lead, ts)
    minute = (ts - own.ts_ms[0]) // MINUTE_MS
    inside = (minute > gap) & (minute < gap + 10 + 1440 - 5)
    after = minute > gap + 10 + 1440 + 10
    assert np.isnan(table[inside]).all()
    assert np.isfinite(table[after]).all()
    assert capitulation_features(own, lead, ts)[inside].shape == table[inside].shape
    assert np.isfinite(capitulation_features(own, lead, ts)[inside]).all()


# {"責務": {"test_quarterly": "四半期の予測は、その四半期の始まり以後の結果を使わない"}}
def test_quarterly_retraining_uses_only_results_known_at_the_quarter_start():
    frame = _pool("XRP", True, days=560)
    train = np.flatnonzero(frame.ts_ms < year_start_ms(2021))
    start = int(np.datetime64("2021-04-01", "ms").astype("int64"))
    nxt = int(np.datetime64("2021-07-01", "ms").astype("int64"))
    in_q2 = np.flatnonzero((frame.ts_ms >= start) & (frame.ts_ms < start + 20 * DAY_MS))
    in_q3 = np.flatnonzero(frame.ts_ms >= nxt)
    # 四半期の始まり以後に確定する結果を壊した行を、同じ手法に渡す
    changed = {
        name: replace(item, ret_bp=np.where(item.avail_ms > start, -item.ret_bp, item.ret_bp))
        for name, item in {**frame.peers, "XRP": frame}.items()
    }
    other = replace(changed["XRP"], peers={k: v for k, v in changed.items() if k != "XRP"})
    registry = default_registry()
    base = registry.build(frame, [CAPITULATION])[0][CAPITULATION](frame, train)
    broken = registry.build(other, [CAPITULATION])[0][CAPITULATION](other, train)
    np.testing.assert_allclose(base(in_q2), broken(in_q2))
    assert not np.allclose(base(in_q3), broken(in_q3))
