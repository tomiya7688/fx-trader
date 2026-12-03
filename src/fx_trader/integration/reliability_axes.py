# {
#   "責務": {
#     "reliability_axes": "手法ごとの判断の記録から、信頼の軸(当たり外れ・自信・安定・リスク・独立性)を別々の数で返す。単一の重みにまとめない"
#   },
#   "補足": [
#     "判断の表は、ts(判断時刻)・dir(向き±1)・conf(自信0〜1)・net(費用後の損益)・decided(結果が確定した時刻)を持つ辞書",
#     "axes_at は、decided が now 以下の行だけを使う(未来の行は使わない)",
#     "設計は docs/features/method-reliability-axes.md"
#   ]
# }
import numpy as np


# {
#   "責務": {"_rank": "同順位は平均の順位にして、順位(1始まり)を返す"},
#   "引数": {"x": "値の配列"},
#   "戻り値": ["順位の配列"]
# }
def _rank(x: np.ndarray) -> np.ndarray:
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    ends = np.cumsum(cnt)
    avg = ends - (cnt - 1) / 2.0
    return avg[inv]


# {
#   "責務": {"_spearman": "順位相関を返す(どちらかが定数なら0)"},
#   "引数": {"a": "配列", "b": "配列"},
#   "戻り値": ["順位相関"]
# }
def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = _rank(a), _rank(b)
    if ra.std() == 0 or rb.std() == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


# {
#   "責務": {"axes_at": "時刻nowまでに確定した判断だけから、手法1つの信頼の軸を返す"},
#   "処理": [
#     "decided <= now の行に絞る(未来を使わない)",
#     "当たり外れ: 的中率・誤判定率・大正解の割合・大失敗の平均・最悪・損益比・期待値",
#     "自信: 較正の傾き・自信の順位相関・自信の幅・過信度(自信上位の誤判定率-全体)",
#     "安定とリスク: 前半と後半の符号の一致・直近との差(劣化)・損失の集中"
#   ],
#   "引数": {
#     "table": "判断の表", "now": "この時刻までに確定した行を使う",
#     "big_q": "大失敗の下位の割合", "recent": "劣化を見る直近の件数", "top_q": "過信を見る自信上位の割合"
#   },
#   "戻り値": ["軸の辞書。件数0ならnだけ"]
# }
def axes_at(
    table: dict, now: float, big_q: float = 0.05, recent: int = 60, top_q: float = 0.2
) -> dict:
    m = table["decided"] <= now
    net = np.asarray(table["net"], dtype=float)[m]
    conf = np.asarray(table["conf"], dtype=float)[m]
    n = int(net.size)
    if n == 0:
        return {"n": 0}
    win = (net > 0).astype(float)
    mis = float((net < 0).mean())
    pos, neg = net[net > 0], net[net < 0]
    k = max(1, int(big_q * n))
    srt = np.sort(net)
    kt = max(1, int(0.1 * n))
    pos_sum = float(pos.sum())
    # 自信と当たりの回帰(較正の傾き): 自信が確率どおりなら1
    cv = conf - conf.mean()
    slope = float((cv * (win - win.mean())).sum() / (cv**2).sum()) if (cv**2).sum() > 0 else 0.0
    top = conf >= np.quantile(conf, 1 - top_q)
    half = n // 2
    loss_total = float(neg.sum())
    return {
        "n": n,
        "hit": float(win.mean()),
        "misjudge": mis,
        "big_win_share": float(srt[-kt:].clip(min=0).sum() / pos_sum) if pos_sum > 0 else 0.0,
        "big_fail_mean": float(srt[:k].mean()),
        "worst": float(srt[0]),
        "payoff": float(pos.mean() / abs(neg.mean())) if len(pos) and len(neg) else 0.0,
        "expectancy": float(net.mean()),
        "calib_slope": slope,
        "conf_rank_corr": _spearman(conf, net),
        "conf_spread": float(conf.std()),
        "overconf": float((net[top] < 0).mean() - mis) if top.any() else 0.0,
        "half_sign_agree": float(np.sign(net[:half].mean()) == np.sign(net[half:].mean()))
        if half > 0
        else 1.0,
        "drift": float(net[-recent:].mean() - net.mean()),
        "loss_concentration": float(srt[:k].clip(max=0).sum() / loss_total)
        if loss_total < 0
        else 0.0,
    }


# {
#   "責務": {"portfolio_stats": "損益の表(日x手法)と重みから、合算の平均・標準偏差・最悪を返す"},
#   "引数": {"x": "日x手法の損益", "w": "重み(合計1)"},
#   "戻り値": ["{mean, std, worst}"]
# }
def portfolio_stats(x: np.ndarray, w: np.ndarray) -> dict:
    s = x @ w
    return {"mean": float(s.mean()), "std": float(s.std()), "worst": float(s.min())}


# {
#   "責務": {"marginal_contribution": "手法を1つ外した時(残りは重みを再び合計1にする)の合算の平均の変化を、手法ごとに返す"},
#   "引数": {"x": "日x手法の損益", "w": "重み(合計1)"},
#   "戻り値": ["手法ごとの限界貢献(全体の平均-外した平均。正なら役に立っている)"]
# }
def marginal_contribution(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    full = portfolio_stats(x, w)["mean"]
    out = np.zeros(x.shape[1])
    for j in range(x.shape[1]):
        keep = np.arange(x.shape[1]) != j
        wj = w[keep] / w[keep].sum()
        out[j] = full - portfolio_stats(x[:, keep], wj)["mean"]
    return out


# {
#   "責務": {"pair_axes": "2つの手法の判断から、判断の一致率と誤りの相関を返す"},
#   "引数": {"dir_a": "手法Aの向き", "dir_b": "手法Bの向き", "net_a": "Aの費用後の損益", "net_b": "Bの費用後の損益"},
#   "戻り値": ["{agree: 同じ向きの割合, err_corr: 外した印(損益<0)の相関}"]
# }
def pair_axes(dir_a, dir_b, net_a, net_b) -> dict:
    ea, eb = (np.asarray(net_a) < 0).astype(float), (np.asarray(net_b) < 0).astype(float)
    corr = 0.0 if ea.std() == 0 or eb.std() == 0 else float(np.corrcoef(ea, eb)[0, 1])
    return {"agree": float((np.asarray(dir_a) == np.asarray(dir_b)).mean()), "err_corr": corr}
