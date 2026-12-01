# ruff: noqa: E501
# {
#   "責務": {"test_survey_common": "調査の共通の測定(重ならない取引、評価の要約)が、手計算の例と合うことを確かめる"}
# }
import numpy as np

from fx_trader.strategies.survey_common import evaluate, make_trades, non_overlap


# {
#   "責務": {"test_non_overlap": "建てている間の合図は無視される"}
# }
def test_non_overlap():
    ts = np.array([0, 10, 60_000, 70_000, 130_000])
    assert non_overlap(ts, 60_000).tolist() == [0, 2, 4]


# {
#   "責務": {"test_make_trades_and_evaluate": "売りの向きは損益の符号が反転し、費用が引かれ、要約に日勝率が出る"}
# }
def test_make_trades_and_evaluate():
    n = 60
    ts = np.arange(n) * 3_600_000 * 6
    score = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    gross = np.where(score > 0, 10.0, -10.0)  # 買った場合の損益。向き通りなら常に+10
    tr = make_trades(ts, score, gross, cost_bp=2.0, hold_ms=60_000)
    assert len(tr.ts) == n
    assert np.allclose(tr.gross_bp, 10.0)
    assert np.allclose(tr.net_bp, 8.0)
    row = evaluate("x", tr, n_trials=3)
    assert row["acc"] == 1.0
    assert row["day_win"] == 1.0
