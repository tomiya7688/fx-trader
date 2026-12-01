# {
#   "責務": {"stops": "取引の列に、日の損失の上限と日の利益の確定を、取引の順に当てはめる"},
#   "補足": [
#     "日の中で、その日の合計損益が-loss_limit_bp以下になったら、以後の取引を見送ります(その取引自体は損益を確定済み)",
#     "利益側のgain_lockは、合計が+gain_lock_bp以上になったら以後を見送ります(日の勝率を守る。期待値は下げうるので既定は使いません)"
#   ]
# }
import numpy as np

from fx_trader.integration.streams import trading_day


# {
#   "責務": {"apply_daily_stop": "取引の列(時刻順)に、日の損失の上限と利益の確定をかけ、採用する取引の印を返す"},
#   "引数": {
#     "ts_ms": "取引の確定時刻(UTCミリ秒、昇順)", "pnl_bp": "取引ごとの損益",
#     "loss_limit_bp": "日の損失の上限(正の値)。Noneは使わない", "gain_lock_bp": "日の利益の確定。Noneは使わない"
#   },
#   "戻り値": {"keep": "採用する取引がTrueの配列"}
# }
def apply_daily_stop(ts_ms, pnl_bp, loss_limit_bp=None, gain_lock_bp=None) -> np.ndarray:
    ts = np.asarray(ts_ms, dtype=np.int64)
    pnl = np.asarray(pnl_bp, dtype=float)
    day = trading_day(ts)
    keep = np.ones(len(ts), dtype=bool)
    cur, total, stopped = None, 0.0, False
    for i in range(len(ts)):
        if day[i] != cur:
            cur, total, stopped = day[i], 0.0, False
        if stopped:
            keep[i] = False
            continue
        total += pnl[i]
        if loss_limit_bp is not None and total <= -loss_limit_bp:
            stopped = True
        elif gain_lock_bp is not None and total >= gain_lock_bp:
            stopped = True
    return keep
