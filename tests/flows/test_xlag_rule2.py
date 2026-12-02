"""条件規則2(静か×先行の直近60秒が向きに大)の合図が、未来を見ず、研究の特徴量と一致することを確かめます。"""

import importlib.util
from pathlib import Path

import numpy as np

from fx_trader.flows import xlag

_root = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "trades_run", _root / "scripts" / "research" / "xlag_trades_run.py"
)
_trades = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_trades)

N = 9000


# {
#   "責務": {"_prices": "ゆっくり揺れる先行側と追随側(円の価格、秒)を作る"},
#   "引数": {"seed": "乱数の種"},
#   "戻り値": ["先行側の価格", "追随側の中値"]
# }
def _prices(seed: int = 0):
    rng = np.random.default_rng(seed)
    base = 10_000.0 * np.exp(np.cumsum(rng.normal(0, 2e-5, N)))
    lead = base * np.exp(rng.normal(0, 1e-5, N))
    follow = np.roll(base, 3)
    return lead, follow


# {
#   "責務": {"test_features_match_research": "vol1hとlead_move60が研究の値と一致する"},
#   "引数": {},
#   "戻り値": []
# }
def test_features_match_research_definition():
    lead, follow = _prices()
    vol, move = xlag.quiet_lead_features(lead, follow)

    class _Book:
        mid = follow
        buy_first = np.full(N, np.nan)
        sell_first = np.full(N, np.nan)

    ref = _trades.features(lead, _Book, np.zeros(N), np.full(N, 150.0), 0)
    sl = slice(3600, N)
    assert np.allclose(vol[sl], ref["vol1h"][sl])
    assert np.allclose(move[sl], ref["lead_move60"][sl])


# {
#   "責務": {"test_rule2_mask_ignores_future": "後ろの価格を変えても前の秒の通過は変わらない"},
#   "引数": {},
#   "戻り値": []
# }
def test_rule2_mask_ignores_future():
    lead, follow = _prices()
    idx = np.arange(4000, 8000, 7)
    side = np.where(np.arange(idx.size) % 2 == 0, 1.0, -1.0)
    kw = dict(vol1h_max=10.0, lead_move60_min=-1e9)
    before = xlag.rule2_keep(lead, follow, idx, side, **kw)
    lead2, follow2 = lead.copy(), follow.copy()
    lead2[6000:] *= 1.5
    follow2[6000:] *= 0.5
    after = xlag.rule2_keep(lead2, follow2, idx, side, **kw)
    early = idx < 6000
    assert early.any() and (before[early] == after[early]).all()


# {
#   "責務": {"test_rule2_requires_quiet_and_direction": "荒れた時と先行が逆向きの時は通さない"},
#   "引数": {},
#   "戻り値": []
# }
def test_rule2_requires_quiet_and_direction():
    lead, follow = _prices()
    lead[5000:] *= 1.004  # 先行が約40bp上がる
    idx = np.array([5030])
    up = xlag.rule2_keep(lead, follow, idx, np.array([1.0]), vol1h_max=10.0, lead_move60_min=20.0)
    down = xlag.rule2_keep(
        lead, follow, idx, np.array([-1.0]), vol1h_max=10.0, lead_move60_min=20.0
    )
    noisy = xlag.rule2_keep(lead, follow, idx, np.array([1.0]), vol1h_max=0.0, lead_move60_min=20.0)
    assert up[0] and not down[0] and not noisy[0]


# {
#   "責務": {"test_run_with_keep_filters_trades": "keepで全部落とすと0件、全部通すと従来と同じ"},
#   "引数": {},
#   "戻り値": []
# }
def test_run_with_keep_filters_trades():
    lead, trades = _world_for_run()
    book = xlag.book(*trades, 0, lead.size)
    base = xlag.run(lead, book, 600, 8.0, 60, 1, 10)
    same = xlag.run(lead, book, 600, 8.0, 60, 1, 10, keep=lambda i, s: np.ones(i.size, bool))
    none = xlag.run(lead, book, 600, 8.0, 60, 1, 10, keep=lambda i, s: np.zeros(i.size, bool))
    assert base[0].size > 0
    assert np.array_equal(base[0], same[0]) and np.array_equal(base[1], same[1])
    assert none[0].size == 0


# {
#   "責務": {"_world_for_run": "先行側が3600秒目に20bp上がり追随が2秒遅れる約定を作る"},
#   "引数": {},
#   "戻り値": ["先行側の円の価格", "追随側の約定"]
# }
def _world_for_run():
    n = 7200
    lead = np.full(n, 10_000.0)
    lead[3600:] *= 1.002
    follow = np.full(n, 10_000.0)
    follow[3602:] *= 1.002
    seconds = np.repeat(np.arange(n), 2)
    side = np.tile(np.array([1, -1], dtype=np.int8), n)
    price = np.repeat(follow, 2) * (1 + side * 0.0001)
    t_ms = seconds * 1000 + np.tile(np.array([100, 200]), n)
    return lead, (t_ms, price, side)
