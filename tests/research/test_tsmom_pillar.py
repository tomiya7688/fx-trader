import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

_p = Path(__file__).resolve().parents[2] / "scripts" / "research" / "tsmom_pillar.py"
_s = importlib.util.spec_from_file_location("tsmom_pillar", _p)
tp = importlib.util.module_from_spec(_s)
_s.loader.exec_module(tp)


# {
#   "責務": {"_prices": "テスト用の株5銘柄の始値・終値を作る(2020年から2026年秋まで)"},
#   "引数": {"seed": "乱数の種"},
#   "戻り値": {"o": "始値表", "c": "終値表"}
# }
def _prices(seed: int = 0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", "2026-09-30")
    cols = ["SPY", "QQQ", "IWM", "1306.T", "1321.T"]
    c = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0, 0.01, (len(idx), 5)), axis=0)), index=idx, columns=cols
    )
    o = c * np.exp(rng.normal(0, 0.002, c.shape))
    return o, c


# {
#   "責務": {"test_signal_ignores_same_day_and_future_close": "建て日dの信号(前日d-1の符号)は、d以降の終値を変えても変わらない"},
#   "引数": {},
#   "戻り値": []
# }
def test_signal_ignores_same_day_and_future_close():
    o, c = _prices()
    d = pd.Timestamp("2022-03-01")
    before = tp.signal_sign(c).shift(1).loc[d]
    c2 = c.copy()
    c2.loc[d:] = c2.loc[d:] * 3.0  # d当日と未来の終値を大きく変える
    after = tp.signal_sign(c2).shift(1).loc[d]
    assert before.equals(after)


# {
#   "責務": {"test_signal_uses_past_only_for_trade_day": "建て日dの損益計算は、信号にd-1までの終値しか使わない(dの前日の符号を変えると変わる、dの符号を変えても建て日dは変わらない)"},
#   "引数": {},
#   "戻り値": []
# }
def test_trade_on_day_uses_previous_day_sign_only():
    o, c = _prices(1)
    costs = pd.Series(10.0, index=c.columns)
    d = pd.Timestamp("2022-06-01")
    pos = tp.signal_sign(c)
    base = tp.PC.daily_net(pos, o, c, costs, 5)
    # d当日の符号だけを反転させても、d の建て損益は変わらない
    pos_d = pos.copy()
    pos_d.loc[d] = -pos_d.loc[d]
    alt = tp.PC.daily_net(pos_d, o, c, costs, 5)
    assert np.isclose(base.loc[d], alt.loc[d])
    # d-1の符号を反転させると、d の建て損益が変わる(d-1の信号で建つことの確認)
    prev = c.index[c.index.get_loc(d) - 1]
    pos_p = pos.copy()
    pos_p.loc[prev] = -pos_p.loc[prev]
    alt2 = tp.PC.daily_net(pos_p, o, c, costs, 5)
    assert not np.isclose(base.loc[d], alt2.loc[d])


# {
#   "責務": {"test_result_excludes_outside_discovery": "発見期間の外の日(前後と保留期間)は結果に入らず、保留期間の価格を変えても指標が変わらない"},
#   "引数": {},
#   "戻り値": []
# }
def test_result_excludes_outside_discovery():
    o, c = _prices(2)
    m = len(c.index)
    a_all = pd.Series(np.linspace(-5, 5, m), index=c.index)
    b_all = pd.Series(np.cos(np.arange(m)), index=c.index)
    base = tp.measure(o, c, a_all, b_all)
    # 保留期間(2026-08-29以降)の価格を大きく変える
    c2 = c.copy()
    o2 = o.copy()
    late = c2.index >= tp.HOLDOUT_START
    c2.loc[late] = c2.loc[late] * 5.0
    o2.loc[late] = o2.loc[late] * 5.0
    changed = tp.measure(o2, c2, a_all, b_all)
    assert base == changed
    # 発見期間の外を切る関数は範囲の外を返さない
    s = pd.Series(1.0, index=c.index)
    sub = tp.discovery_only(s)
    assert sub.index.min() >= tp.DISC_START
    assert sub.index.max() <= tp.DISC_END


# {
#   "責務": {"test_judge_three_conditions": "3条件の判定が仕様どおり(平均・t・相関の両定義)に動く"},
#   "引数": {},
#   "戻り値": []
# }
def test_judge_three_conditions():
    ok = {
        "平均_bp_per_day": 1.0,
        "件数": 100,
        "HAC_t": 2.5,
        "相関_C3_両方建て日": 0.1,
        "相関_C3_全日0埋め": 0.1,
        "相関_C4_両方建て日": -0.2,
        "相関_C4_全日0埋め": 0.0,
    }
    assert tp.judge(ok)["採用候補"] is True
    bad = dict(ok, HAC_t=1.9)
    assert tp.judge(bad)["採用候補"] is False
    bad2 = dict(ok, **{"相関_C4_全日0埋め": 0.31})
    assert tp.judge(bad2)["採用候補"] is False
