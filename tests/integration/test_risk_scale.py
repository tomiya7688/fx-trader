"""流れの変動を、過去だけでそろえる部品を確かめます。"""

import numpy as np
import pytest

from fx_trader.integration.risk_scale import scale_book
from fx_trader.integration.streams import StreamBook


# {
#   "責務": {"_book": "荒い流れ、静かな流れ、たまにしか取引しない流れの表を作る"},
#   "引数": {"days": "日数"},
#   "戻り値": {"book": "StreamBook"}
# }
def _book(days: int = 200) -> StreamBook:
    rng = np.random.default_rng(3)
    pnl = np.stack(
        [rng.normal(0, 200, days), rng.normal(0, 4, days), rng.normal(0, 20, days)], axis=1
    )
    active = np.ones((days, 3), dtype=bool)
    active[:, 2] = np.arange(days) % 5 == 0
    pnl = np.where(active, pnl, 0.0)
    trades = np.where(active, 2.0, 0.0)
    return StreamBook(
        np.arange(days), ("wild", "calm", "rare"), ("a", "b", "c"), pnl, active, trades=trades
    )


# {
#   "責務": {"test_active_day_risk_matches_target": "取引した日の変動が目標に近くなる"},
#   "引数": {},
#   "戻り値": []
# }
def test_active_day_risk_matches_target():
    found = scale_book(_book(), target_bp=50.0, lookback=100, min_active=10, cap=50.0)
    for j in (0, 1, 2):
        values = found.pnl[100:, j][found.active[100:, j]]
        assert values.std() == pytest.approx(50.0, rel=0.35)


# {
#   "責務": {"test_factor_uses_only_earlier_days": "後の日を変えても前の結果は同じ"},
#   "引数": {},
#   "戻り値": []
# }
def test_factor_uses_only_earlier_days():
    book = _book()
    base = scale_book(book, 50.0, lookback=60, min_active=10, cap=50.0)
    changed = book.pnl.copy()
    changed[150:] *= 30
    other = scale_book(
        StreamBook(book.days, book.names, book.groups, changed, book.active, trades=book.trades),
        50.0,
        lookback=60,
        min_active=10,
        cap=50.0,
    )
    assert np.array_equal(base.pnl[:150], other.pnl[:150])
    # 150日目の倍率も前の日だけで決まるので、値の30倍がそのまま出ます
    assert np.allclose(other.pnl[150], base.pnl[150] * 30)


# {
#   "責務": {"test_short_history_is_not_eligible_and_cap_holds": "履歴不足は使わず倍率は上限まで"},
#   "引数": {},
#   "戻り値": []
# }
def test_short_history_is_not_eligible_and_cap_holds():
    book = _book()
    found = scale_book(book, 50.0, lookback=60, min_active=10, cap=5.0)
    assert not found.active[:10, 0].any()
    assert (found.pnl[:10] == 0).all()
    used = found.active[:, 1]
    assert np.allclose(found.pnl[used, 1], book.pnl[used, 1] * 5.0)
    assert np.allclose(found.trades[used, 1], 10.0)
