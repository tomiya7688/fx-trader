# {
#   "責務": {
#     "weighting": "流れごとの『信頼度』を、直近の成績から推定して重みの素点にする(均等でも固定でもない、適応する重み)"
#   },
#   "補足": [
#     "どの方式も、第t日より前の履歴だけを受け取ります(未来を使わない)",
#     "素点は0以上で、合計や上限は呼ぶ側(combiner)がそろえます",
#     "select: 稼働日の日シャープが基準以上の流れを、1/標準偏差で重み付け(従来)",
#     "ewma: 指数の減衰つきの平均と分散を、縮めた日シャープで評価。重みは 縮めた平均/分散(ケリー型)",
#     "hedge: 指数加重(Hedge)。基準化した損益の減衰つき累積を、指数で重みにする(後悔の上限がある逐次学習)",
#     "mv: 縮めた共分散と縮めた平均から、平均分散の最適(接点)を出し、負を0にする",
#     "adaptive: predict.adaptive_blend と同じ考え方。縮めた平均の信頼下限(平均−z×標準誤差)の正の部分を、分散で割る。下限が0以下の流れは0",
#     "ctx: 今日と同じ場面(context)だった過去の日だけの成績を、全体の成績へ縮めて使う(場面ごとの強さ)"
#   ]
# }
import numpy as np

# adaptive方式の、信頼下限の倍率(predict.adaptive_blendの既定と同じ)
ADAPTIVE_Z = 1.0


# {
#   "責務": {"decay_weights": "新しい日ほど大きい、半減期つきの重みを返す"},
#   "引数": {"n": "日数", "halflife": "半減期(日)"},
#   "戻り値": {"w": "長さnの重み(最後の日が最大)"}
# }
def decay_weights(n: int, halflife: float) -> np.ndarray:
    return 0.5 ** ((n - 1 - np.arange(n)) / max(halflife, 1e-9))


# {
#   "責務": {"_wstats": "稼働日だけの、重み付きの平均・標準偏差・有効日数を返す"},
#   "引数": {"v": "損益(稼働日の分)", "w": "重み"},
#   "戻り値": {"stats": "(平均, 標準偏差, 有効日数)"}
# }
def _wstats(v: np.ndarray, w: np.ndarray) -> tuple[float, float, float]:
    sw = w.sum()
    if sw <= 0 or len(v) < 2:
        return 0.0, 0.0, 0.0
    m = float((w * v).sum() / sw)
    var = float((w * (v - m) ** 2).sum() / sw)
    n_eff = float(sw**2 / (w**2).sum())
    return m, var**0.5, n_eff


# {
#   "責務": {"raw_scores": "方式ごとに、流れの重みの素点(0以上)を返す"},
#   "引数": {
#     "method": "select/ewma/hedge/mv/ctx/adaptive", "x": "履歴の損益(日×流れ)", "act": "履歴の稼働(日×流れ)",
#     "policy": "Policy(半減期・縮め・eta等)", "ctx_hist": "履歴の場面(日)。ctx方式のみ", "ctx_now": "今日の場面"
#   },
#   "戻り値": {"score": "長さ流れ数の素点"}
# }
def raw_scores(method, x, act, policy, ctx_hist=None, ctx_now=None) -> np.ndarray:
    n = x.shape[1]
    s = np.zeros(n)
    hl = policy.halflife_days
    if method == "mv":
        return _mv_scores(x, act, policy)
    dw = decay_weights(len(x), hl)
    for j in range(n):
        a = act[:, j]
        if a.sum() < policy.min_active:
            continue
        v, w = x[a, j], dw[a]
        if method == "select":
            # 新しい日ほど重く(半減期つき)。全期間を同じ重みで見ない
            m, sd, _ = _wstats(v, w)
            if sd > 1e-9 and m / sd >= policy.min_sharpe:
                s[j] = 1.0 / sd
        elif method == "ewma":
            m, sd, ne = _wstats(v, w)
            if sd > 1e-9:
                m *= ne / (ne + policy.shrink_k)
                s[j] = max(0.0, m) / sd**2 if m / sd >= policy.min_sharpe else 0.0
        elif method == "adaptive":
            # predict.adaptive_blendの、縮めた平均の信頼下限(z=1)を日の損益に当てはめる
            m, sd, ne = _wstats(v, w)
            if sd > 1e-9:
                level = m * ne / (ne + policy.shrink_k)
                lower = level - ADAPTIVE_Z * sd / (ne + policy.shrink_k) ** 0.5
                s[j] = max(0.0, lower) / sd**2
        elif method == "hedge":
            m, sd, ne = _wstats(v, w)
            if sd > 1e-9:
                s[j] = float(
                    np.exp(np.clip(policy.eta * (w * v / sd).sum() / max(ne, 1.0), -30, 30))
                )
        elif method == "ctx":
            if ctx_hist is None:
                raise ValueError("ctx方式には場面(context)が要ります")
            m, sd, ne = _wstats(v, w)
            same = ctx_hist[a] == ctx_now
            if sd > 1e-9:
                mc, sdc, nc = _wstats(v[same], w[same]) if same.sum() >= 3 else (m, sd, 0.0)
                k = policy.ctx_k
                mm = (nc * mc + k * m) / (nc + k)
                ss = ((nc * sdc**2 + k * sd**2) / (nc + k)) ** 0.5
                mm *= ne / (ne + policy.shrink_k)
                s[j] = max(0.0, mm) / ss**2 if ss > 1e-9 and mm / ss >= policy.min_sharpe else 0.0
        else:
            raise ValueError(f"未知の方式: {method}")
    return s


# 平均分散(接点)の素点。共分散は対角へ縮め、平均は0へ縮める
def _mv_scores(x, act, policy) -> np.ndarray:
    n = x.shape[1]
    ok = act.sum(0) >= policy.min_active
    s = np.zeros(n)
    if ok.sum() == 0:
        return s
    dw = decay_weights(len(x), policy.halflife_days)
    xs = x[:, ok]
    sw = dw.sum()
    mu = (dw[:, None] * xs).sum(0) / sw
    xc = xs - mu
    cov = ((dw[:, None] * xc).T @ xc) / sw
    d = np.diag(np.diag(cov))
    cov = (1 - policy.mv_shrink) * cov + policy.mv_shrink * d
    ne = sw**2 / (dw**2).sum()
    mu = mu * ne / (ne + policy.shrink_k)
    try:
        w = np.linalg.solve(cov + 1e-9 * np.eye(len(cov)), mu)
    except np.linalg.LinAlgError:
        return s
    s[ok] = np.maximum(w, 0.0)
    return s
