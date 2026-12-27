from dataclasses import replace

import numpy as np

from fx_trader.predict import meta_gate
from fx_trader.predict import scoreboard as sb

_DAY = 86_400_000


# {
#   "責務": {"_predictions": "時刻が当たり外れを決める、2銘柄の小さな予想を作る"},
#   "引数": {"days": "日数", "seed": "乱数の種"},
#   "戻り値": {"p": "予想"}
# }
def _predictions(days: int = 300, seed: int = 0) -> sb.Predictions:
    rng = np.random.default_rng(seed)
    ts = np.repeat(np.arange(days * 4) * (_DAY // 4), 2)
    n = len(ts)
    p_up = np.where(rng.random(n) < 0.5, 0.7, 0.3)
    good = (ts % _DAY) < _DAY // 2
    right = rng.random(n) < np.where(good, 0.9, 0.1)
    change = np.where(right == (p_up > 0.5), 0.01, -0.01)
    one = np.ones(n)
    return sb.Predictions(
        ts, np.tile([0, 1], n // 2), change, one, one * 1e-4, p_up, one * 0.01,
        -one, one, one * 0.01, one * 0.0001, 1,
    )  # fmt: skip


_CONFIG = meta_gate.GateConfig(min_history_days=60, block_days=30, min_train_rows=50)


# {
#   "責務": {"test_gate_only_vetoes_and_learns": "門は見送りだけをし、外れやすい時間帯を見送る"},
#   "引数": {},
#   "戻り値": []
# }
def test_gate_only_vetoes_and_learns():
    p = _predictions()
    gated = meta_gate.apply_gate(p, 240, _CONFIG)
    changed = gated.predictions.p_up != p.p_up
    assert changed.any() and np.all(gated.predictions.p_up[changed] == 0.5)
    assert not changed[~gated.evaluated].any()
    assert p.ts_ms[gated.evaluated].min() >= 60 * _DAY
    bad = gated.evaluated & ((p.ts_ms % _DAY) >= _DAY // 2)
    assert changed[bad].mean() > 0.9
    assert changed[gated.evaluated & ~bad].mean() < 0.1
    found = meta_gate.evaluate_gate(p, 240, _CONFIG, 100_000, 20.0)
    assert found["passed"] and found["gated"]["trades"] < found["base"]["trades"]


# {
#   "責務": {"test_gate_ignores_future": "確定を待つ幅より後の結果を裏返しても判定は同じ"},
#   "引数": {},
#   "戻り値": []
# }
def test_gate_ignores_future():
    p = _predictions()
    before = meta_gate.apply_gate(p, 240, _CONFIG)
    # 4番目の区切り(150日から180日)の始めの7日前以降の結果を、全部裏返す
    start = 150 * _DAY
    change = np.where(p.ts_ms >= start - 7 * _DAY, -p.change, p.change)
    after = meta_gate.apply_gate(replace(p, change=change), 240, _CONFIG)
    seen = p.ts_ms < start + 30 * _DAY
    np.testing.assert_array_equal(before.predictions.p_up[seen], after.predictions.p_up[seen])
