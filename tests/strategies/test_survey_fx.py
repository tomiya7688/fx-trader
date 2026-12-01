# ruff: noqa: E501
# {
#   "責務": {"test_survey_fx": "為替の調査の手法が、買いはask、売りはbidで入り、費用が価格差から出ることを確かめる"}
# }
import numpy as np
import pytest

# pandasは任意の依存。ない環境ではこのテストを飛ばす
pd = pytest.importorskip("pandas")

from fx_trader.strategies.survey_fx import event_trades, fix_trades  # noqa: E402

MIN = 60_000
DAY = 86_400_000


# {
#   "責務": {"_fx": "一定の価格差(0.02)をもつ、緩やかに上がる1分足を作る"},
#   "戻り値": {"df": "bid、ask"}
# }
def _fx():
    idx = np.arange(0, 10 * DAY, MIN)
    mid = 100 + np.arange(len(idx)) * 1e-5
    return pd.DataFrame({"bid": mid - 0.01, "ask": mid + 0.01}, index=idx)


# {
#   "責務": {"test_fix_trades_long_pays_spread": "買いの費用前は中値の上昇、費用後はそこから価格差を引いた値になる"}
# }
def test_fix_trades_long_pays_spread():
    tr = fix_trades(_fx(), 60, 120, 1)
    assert len(tr.ts) > 0
    assert np.all(tr.gross_bp > 0)
    assert np.all(tr.net_bp < tr.gross_bp)
    assert np.allclose(tr.gross_bp - tr.net_bp, 2.0, atol=0.2)  # 0.02/100=2bp


# {
#   "責務": {"test_event_trades_direction": "上がり続ける相場では、続きを買う(sign=1)は費用前が正、戻りを売る(sign=-1)は負"}
# }
def test_event_trades_direction():
    ev = np.array([2 * DAY, 3 * DAY, 4 * DAY], dtype=np.int64)
    cont = event_trades(_fx(), ev, first=5, hold=30, sign=1)
    rev = event_trades(_fx(), ev, first=5, hold=30, sign=-1)
    assert np.all(cont.gross_bp > 0) and np.all(rev.gross_bp < 0)
