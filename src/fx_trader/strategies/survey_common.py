# ruff: noqa: E501
# {
#   "責務": {"survey_common": "調査で試す手法の共通の測定。取引の列から、費用後の期待値、正解率、自信度別の正解率、日勝率、日シャープ、試した数の補正を出し、日の損益の流れをCSVにする"},
#   "補足": [
#     "重ならない取引だけを数える(建てている間は次の合図を無視する)",
#     "日の区切りは integration.streams.trading_day(日本時間7時)に合わせる",
#     "試した数の補正はBonferroni。日の損益の平均のt値を、試した数Nの両側の基準と比べる"
#   ]
# }
from dataclasses import dataclass
from math import erf, sqrt

import numpy as np

from fx_trader.integration.streams import Stream, streams_from_trades

COVERAGES = (0.5, 0.2, 0.1, 0.05, 0.02)


# {
#   "責務": {"Trades": "重ならない取引の一覧"},
#   "フィールド": {"ts": "建てた時刻(ミリ秒)", "side": "+1か-1", "conf": "自信(大きいほど強い)", "net_bp": "費用後の損益(bp)", "gross_bp": "費用前の損益(bp)"}
# }
@dataclass(frozen=True)
class Trades:
    ts: np.ndarray
    side: np.ndarray
    conf: np.ndarray
    net_bp: np.ndarray
    gross_bp: np.ndarray


# {
#   "責務": {"non_overlap": "合図の時刻の列から、建てている間(hold_ms)は次を無視した取引の添字を選ぶ"},
#   "引数": {"ts": "合図の時刻(昇順)", "hold_ms": "保有の長さ"},
#   "戻り値": {"idx": "選んだ添字"}
# }
def non_overlap(ts: np.ndarray, hold_ms: int) -> np.ndarray:
    keep = []
    free = -1
    for i, t in enumerate(ts):
        if t >= free:
            keep.append(i)
            free = t + hold_ms
    return np.array(keep, dtype=np.int64)


# {
#   "責務": {"make_trades": "合図から取引の一覧を作る"},
#   "引数": {"ts": "合図の時刻", "score": "合図(符号が向き、絶対値が自信)", "gross_bp": "買った場合の費用前の損益(bp、売りは符号を反転して使う)", "cost_bp": "往復の費用(bp)", "hold_ms": "保有", "min_conf": "この自信未満は建てない"},
#   "戻り値": {"trades": "Trades"}
# }
def make_trades(ts, score, gross_bp, cost_bp, hold_ms, min_conf=0.0) -> Trades:
    ok = np.isfinite(score) & np.isfinite(gross_bp) & (np.abs(score) > min_conf)
    ts, score, gross_bp = ts[ok], score[ok], gross_bp[ok]
    idx = non_overlap(ts, hold_ms)
    ts, score, gross_bp = ts[idx], score[idx], gross_bp[idx]
    side = np.sign(score).astype(int)
    g = side * gross_bp
    return Trades(ts, side, np.abs(score), g - cost_bp, g)


# {
#   "責務": {"_norm_cdf": "標準正規分布の累積確率"}, "引数": {"x": "値"}, "戻り値": {"p": "確率"}
# }
def _norm_cdf(x: float) -> float:
    return 0.5 * (1 + erf(x / sqrt(2)))


# {
#   "責務": {"evaluate": "取引の一覧を、費用後の期待値、正解率、自信度別の正解率、日勝率、日シャープ、補正後のp値で要約する"},
#   "引数": {"name": "名前", "tr": "Trades", "n_trials": "試した数(Bonferroni)"},
#   "戻り値": {"row": "辞書"}
# }
def evaluate(name: str, tr: Trades, n_trials: int) -> dict:
    n = len(tr.ts)
    if n < 30:
        return {"name": name, "n": n, "note": "取引が少なすぎる"}
    win = tr.gross_bp > 0
    row = {
        "name": name, "n": n, "net_bp": round(float(tr.net_bp.mean()), 2),
        "gross_bp": round(float(tr.gross_bp.mean()), 2), "acc": round(float(win.mean()), 4),
    }  # fmt: skip
    order = np.argsort(-tr.conf)
    for c in COVERAGES:
        k = max(int(n * c), 10)
        if k > n:
            continue
        sel = order[:k]
        row[f"acc_top{int(c * 100)}"] = round(float(win[sel].mean()), 4)
        row[f"net_top{int(c * 100)}"] = round(float(tr.net_bp[sel].mean()), 2)
    st = streams_from_trades(name, "survey", tr.ts, tr.net_bp)
    d = st.pnl_bp
    row["days"] = len(d)
    row["day_win"] = round(float((d > 0).mean()), 4)
    sd = float(d.std(ddof=1)) if len(d) > 2 else float("nan")
    row["day_sharpe"] = round(float(d.mean() / sd), 4) if sd > 0 else float("nan")
    t = float(d.mean() / (sd / sqrt(len(d)))) if sd > 0 else 0.0
    p = 2 * (1 - _norm_cdf(abs(t)))
    row["t_day"] = round(t, 2)
    row["p_bonf"] = round(min(1.0, p * n_trials), 4)
    row["n_trials"] = n_trials
    return row


# {
#   "責務": {"to_stream": "取引の一覧を、日の損益の流れにする"},
#   "引数": {"name": "流れの名前", "tr": "Trades", "group": "仲間の名前"},
#   "戻り値": {"stream": "Stream"}
# }
def to_stream(name: str, tr: Trades, group: str = "survey") -> Stream:
    return streams_from_trades(name, group, tr.ts, tr.net_bp)


# {
#   "責務": {"fwd_gross_bp": "足の時刻の列から、遅れ(delay_bars)の後に入り、hold_bars後に出る買いの費用前損益(bp)を返す"},
#   "引数": {"close": "終値(index=足の始まり、1分間隔で欠けは許す)", "ts": "合図の足の始まり", "delay_bars": "遅れ(足)", "hold_bars": "保有(足)"},
#   "戻り値": {"gross": "bp。入りか出の価格が無い時はnan"}
# }
def fwd_gross_bp(close, ts: np.ndarray, delay_bars: int, hold_bars: int) -> np.ndarray:
    # 合図の足の終わり(+1足)に分かる情報なので、入りは合図の足の次の足の終値からさらに遅れ分
    t_in = ts + (1 + delay_bars) * 60_000
    t_out = t_in + hold_bars * 60_000
    p_in = close.reindex(t_in).to_numpy()
    p_out = close.reindex(t_out).to_numpy()
    return (p_out / p_in - 1.0) * 1e4
