# {
#   "責務": {
#     "attribution": "統合の結果について、どの手法(流れ)の評価・重み付けが、勝ちの日・負けの日につながったかを、寄与・反実仮想・選択の腕・信頼度の較正で分析する"
#   },
#   "補足": [
#     "寄与 = その日の重み × その日の損益。日の損益は寄与の和です",
#     "反実仮想 = その流れを外した(重みを他へ配り直した)時の日勝率の変化(leave-one-out)",
#     "選択の腕 = 重みと、その日の実現損益の順位相関(重みが良い流れへ寄っていたか)。等配分との差も出す",
#     "信頼度の較正 = 推定した信頼度(縮めた日シャープ)の十分位ごとの、その後の実現の日シャープ"
#   ]
# }
import numpy as np

from fx_trader.integration.combiner import CombinerResult
from fx_trader.integration.streams import StreamBook


# {
#   "責務": {"contributions": "日×流れの寄与(重み×損益)を返す"},
#   "引数": {"book": "表", "res": "CombinerResult"},
#   "戻り値": {"C": "日×流れの寄与"}
# }
def contributions(book: StreamBook, res: CombinerResult) -> np.ndarray:
    return res.weights * book.pnl


# {
#   "責務": {"stream_attribution": "流れごとに、全体への寄与、勝ちの日・負けの日での寄与、負けの日の主因になった回数を返す"},
#   "引数": {"book": "表", "res": "CombinerResult"},
#   "戻り値": {"rows": "流れごとの辞書の一覧(寄与の大きい順)"}
# }
def stream_attribution(book: StreamBook, res: CombinerResult) -> list[dict]:
    C = contributions(book, res)
    act = res.active
    total = C[act].sum(1)
    win_days, loss_days = total > 0, total <= 0
    Ca = C[act]
    worst = np.argmin(Ca, axis=1) if len(Ca) else np.array([], dtype=int)
    rows = []
    for j, name in enumerate(book.names):
        used = (res.weights[act, j] > 0).sum()
        rows.append(
            {
                "stream": name,
                "days_used": int(used),
                "mean_weight": float(res.weights[act, j].mean()) if len(Ca) else 0.0,
                "total_bp": float(Ca[:, j].sum()),
                "on_win_days_bp": float(Ca[win_days, j].sum()),
                "on_loss_days_bp": float(Ca[loss_days, j].sum()),
                "worst_contributor_on_loss_days": int(((worst == j) & loss_days).sum()),
            }
        )
    return sorted(rows, key=lambda r: -r["total_bp"])


# {
#   "責務": {"leave_one_out": "流れを1本ずつ外した時の、日勝率・日平均の変化を返す(外した分は残りへ按分)"},
#   "引数": {"book": "表", "res": "CombinerResult", "top": "調べる流れの数(重みの大きい順)"},
#   "戻り値": {"rows": "流れごとの、外した時の日勝率の変化(正なら外したほうが良い=その流れは足を引っ張っていた)"}
# }
def leave_one_out(book: StreamBook, res: CombinerResult, top: int = 30) -> list[dict]:
    act = res.active
    base = res.weights[act]
    pn = book.pnl[act]
    day_total = (base * pn).sum(1)
    base_win = float((day_total > 0).mean()) if len(day_total) else 0.0
    order = np.argsort(-base.mean(0))[:top]
    rows = []
    for j in order:
        w = base.copy()
        w[:, j] = 0.0
        s = w.sum(1)
        keep = s > 0
        scale = np.where(keep, base.sum(1) / np.where(keep, s, 1.0), 0.0)
        alt = (w * pn).sum(1) * scale
        rows.append(
            {
                "stream": book.names[j],
                "win_rate_change": float((alt[keep] > 0).mean() - base_win) if keep.any() else 0.0,
                "mean_change_bp": float(alt.mean() - day_total.mean()),
            }
        )
    return sorted(rows, key=lambda r: -r["win_rate_change"])


# {
#   "責務": {"selection_skill": "重み付けの腕を測る。重みと実現損益の順位相関(日ごと)、重み付き的中率、等配分との日損益の差を返す"},
#   "引数": {"book": "表", "res": "CombinerResult"},
#   "戻り値": {"skill": "mean_rank_corr、weighted_hit、vs_equal_weight_bp、勝ちの日の割合の差"}
# }
def selection_skill(book: StreamBook, res: CombinerResult) -> dict:
    corr, hit, diff, wins_w, wins_e = [], [], [], [], []
    for t in np.where(res.active)[0]:
        w, x, a = res.weights[t], book.pnl[t], book.active[t]
        m = a & (w > 0)
        if m.sum() < 2:
            continue
        rw = np.argsort(np.argsort(w[m]))
        rx = np.argsort(np.argsort(x[m]))
        if m.sum() >= 3 and rw.std() > 0 and rx.std() > 0:
            corr.append(float(np.corrcoef(rw, rx)[0, 1]))
        hit.append(float((w[m] * (x[m] > 0)).sum() / w[m].sum()))
        eq = x[a].mean() if a.any() else 0.0
        diff.append(float((w * x).sum() - eq))
        wins_w.append((w * x).sum() > 0)
        wins_e.append(eq > 0)
    if not diff:
        return {}
    return {
        "mean_rank_corr": float(np.mean(corr)) if corr else 0.0,
        "weighted_hit": float(np.mean(hit)),
        "vs_equal_weight_bp": float(np.mean(diff)),
        "win_rate_weighted": float(np.mean(wins_w)),
        "win_rate_equal": float(np.mean(wins_e)),
    }


# {
#   "責務": {"reliability_calibration": "推定した信頼度(縮めた日シャープ)の十分位ごとの、その後の実現の日シャープを返す(信頼度が当たっていたか)"},
#   "引数": {"book": "表", "lookback": "信頼度の推定の日数", "horizon": "その後を測る日数", "step": "標本の間隔(日)"},
#   "戻り値": {"rows": "十分位ごとの(推定の平均, 実現の平均, 件数)。単調に増えていれば信頼度は有効"}
# }
def reliability_calibration(
    book: StreamBook, lookback: int = 90, horizon: int = 30, step: int = 15
) -> list[dict]:
    est, real = [], []
    t_n, n = book.pnl.shape
    for t in range(lookback, t_n - horizon, step):
        for j in range(n):
            a = book.active[t - lookback : t, j]
            b = book.active[t : t + horizon, j]
            if a.sum() < 20 or b.sum() < 10:
                continue
            v, f = book.pnl[t - lookback : t, j][a], book.pnl[t : t + horizon, j][b]
            if v.std() < 1e-9 or f.std() < 1e-9:
                continue
            est.append(v.mean() / v.std() * len(v) / (len(v) + 20.0))
            real.append(f.mean() / f.std())
    if len(est) < 20:
        return []
    est, real = np.array(est), np.array(real)
    edges = np.quantile(est, np.linspace(0, 1, 11))
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (est >= lo) & (est <= hi)
        rows.append(
            {
                "est_mean": float(est[m].mean()),
                "realized_mean": float(real[m].mean()),
                "n": int(m.sum()),
            }
        )
    return rows


# {
#   "責務": {"loss_day_autopsy": "負けた日ごとに、最も足を引っ張った流れ・その重み・直前の信頼度・場面を返す(負けの原因の分類)"},
#   "引数": {"book": "表", "res": "CombinerResult", "top": "最悪の日の数"},
#   "戻り値": {"rows": "日、損益、主因の流れ、その寄与、重み、場面"}
# }
def loss_day_autopsy(book: StreamBook, res: CombinerResult, top: int = 15) -> list[dict]:
    C = contributions(book, res)
    days = np.where(res.active)[0]
    tot = C[days].sum(1)
    order = np.argsort(tot)[:top]
    rows = []
    for k in order:
        if tot[k] >= 0:
            break
        t = days[k]
        j = int(np.argmin(C[t]))
        rows.append(
            {
                "day": int(book.days[t]),
                "total_bp": float(tot[k]),
                "worst_stream": book.names[j],
                "its_bp": float(C[t, j]),
                "its_weight": float(res.weights[t, j]),
                "context": int(book.context[t]) if book.context is not None else None,
                "n_streams_used": int((res.weights[t] > 0).sum()),
            }
        )
    return rows
