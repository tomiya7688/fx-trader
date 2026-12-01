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
#     "policy": "Policy(半減期・縮め・eta等)", "meta": "流れごとの手法・銘柄・商品群の名前(方式pool)", "ctx_hist": "履歴の場面(日)。ctx方式のみ", "ctx_now": "今日の場面"
#   },
#   "戻り値": {"score": "長さ流れ数の素点"}
# }
def raw_scores(method, x, act, policy, ctx_hist=None, ctx_now=None, meta=None) -> np.ndarray:
    n = x.shape[1]
    s = np.zeros(n)
    hl = policy.halflife_days
    if method == "pool":
        return _pool_scores(x, act, policy, meta)
    if method == "mv":
        return _mv_scores(x, act, policy)
    dw = decay_weights(len(x), hl)
    for j in range(n):
        a = act[:, j]
        if a.sum() < policy.min_active:
            continue
        v, w = x[a, j], dw[a]
        if method == "equal":
            # 選ばない候補(基準)。稼働の足りる流れを同じ重みで持つ。統合が等配分に負けないよう、メタ選択の腕に入れる
            s[j] = 1.0
        elif method == "select":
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
        elif method == "hier":
            s[j] = _hier_score(x[:, j], a, dw, ctx_hist, ctx_now, policy)
        elif method == "multi":
            s[j] = _multi_score(v, w, policy)
        elif method == "topk":
            # 減衰つきシャープ。あとで上位k本だけを同じ重みで持つ(重みの付け方で薄まらない、素直な追従)
            m, sd, _ = _wstats(v, w)
            s[j] = m / sd if sd > 1e-9 else 0.0
        else:
            raise ValueError(f"未知の方式: {method}")
    if method == "topk":
        order = np.argsort(-s)[: max(1, policy.top_k)]
        keep = np.zeros(n)
        keep[[i for i in order if s[i] > 0]] = 1.0
        return keep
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


# {
#   "責務": {"_multi_score": "複数の指標を掛け合わせた信頼度を、重みの素点にする(どれか1つが悪い流れは小さくなる)"},
#   "処理": [
#     "平均の符号が負なら0。ケリー型の基本 = 縮めた平均÷分散",
#     "日勝率の下限(Wilson)が0.5を超える度合い、損益の比(平均の勝ち÷平均の負け)、最悪5%の平均に対する平均の大きさ、前半と後半の符号の一致を、0〜1の係数にして掛ける"
#   ],
#   "引数": {"v": "稼働日の損益(古い順)", "w": "減衰の重み", "policy": "方針"},
#   "戻り値": {"score": "素点(0以上)"}
# }
def _multi_score(v: np.ndarray, w: np.ndarray, policy) -> float:
    m, sd, ne = _wstats(v, w)
    if sd <= 1e-9 or len(v) < 10:
        return 0.0
    m *= ne / (ne + policy.shrink_k)
    if m <= 0:
        return 0.0
    n = len(v)
    wins = int((v > 0).sum())
    z = 1.0
    p = wins / n
    lower = (p + z * z / (2 * n) - z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (
        1 + z * z / n
    )
    f_win = float(np.clip((lower - 0.4) / 0.2, 0.0, 1.0))
    pos, neg = v[v > 0], v[v < 0]
    ratio = (pos.mean() / abs(neg.mean())) if len(pos) and len(neg) else 2.0
    f_ratio = float(np.clip(ratio / 1.0, 0.0, 1.0))
    tail = float(np.mean(v[v <= np.quantile(v, 0.05)]))
    f_tail = float(
        np.clip(1.0 - abs(min(tail, 0.0)) / (abs(tail) + 10.0 * m + 1e-9) * 0.5, 0.2, 1.0)
    )
    half = n // 2
    f_half = 1.0 if np.sign(v[:half].mean()) == np.sign(v[half:].mean()) else 0.5
    return float(m / sd**2 * (0.25 + 0.75 * f_win) * (0.25 + 0.75 * f_ratio) * f_tail * f_half)


# {
#   "責務": {"_hier_score": "全体・直近の期間・今日と同じ場面の3層の信頼度を、縮めて重ね、ケリー型の素点にする"},
#   "処理": [
#     "全体: 履歴すべてを、長い半減期(期間の半減期の6倍)で減衰して平均・分散を出す",
#     "期間: 直近の短い半減期(policy.halflife_days)で、全体へ縮める",
#     "場面: 今日と同じ場面だった日だけ(中ほどの半減期)で、期間の推定へ縮める。場面の件数が少ないほど、期間の推定に近づく"
#   ],
#   "引数": {"col": "1流れの履歴の損益", "a": "稼働の印", "dw": "短い半減期の重み", "ctx_hist": "履歴の場面", "ctx_now": "今日の場面", "policy": "方針"},
#   "戻り値": {"score": "素点(0以上)"}
# }
def _hier_score(col, a, dw, ctx_hist, ctx_now, policy) -> float:
    v = col[a]
    if len(v) < max(policy.min_active, 10):
        return 0.0
    n_all = len(col)
    long_w = decay_weights(n_all, policy.halflife_days * 6.0)[a]
    mg, sg, ng = _wstats(v, long_w)
    mp, sp, npp = _wstats(v, dw[a])
    if sg <= 1e-9 or sp <= 1e-9:
        return 0.0
    k = policy.shrink_k
    # 期間の推定を、全体へ縮める
    m1 = (npp * mp + k * mg) / (npp + k)
    s1 = ((npp * sp**2 + k * sg**2) / (npp + k)) ** 0.5
    m2, s2 = m1, s1
    if ctx_hist is not None and ctx_now is not None and ctx_now != 0:
        same = ctx_hist[a] == ctx_now
        if same.sum() >= 5:
            mid_w = decay_weights(n_all, policy.halflife_days * 3.0)[a]
            mc, sc, nc = _wstats(v[same], mid_w[same])
            if sc > 1e-9:
                m2 = (nc * mc + policy.ctx_k * m1) / (nc + policy.ctx_k)
                s2 = ((nc * sc**2 + policy.ctx_k * s1**2) / (nc + policy.ctx_k)) ** 0.5
    ne = npp
    m2 *= ne / (ne + k)
    return max(0.0, m2) / s2**2 if s2 > 1e-9 and m2 / s2 >= policy.min_sharpe else 0.0


# {
#   "責務": {"_pool_scores": "手法×銘柄×商品群の階層で、流れの平均と分散を縮めて推定し、ケリー型の素点にする"},
#   "処理": [
#     "各流れの、減衰つきの平均・分散・有効日数を求める",
#     "階層: 全体 ← 商品群 ← {同じ商品群の同じ手法(銘柄をまたぐ)、同じ商品群の同じ銘柄(手法をまたぐ)} ← 流れ",
#     "上の層の平均は、有効日数で重みを付けた平均。下の層は、自分の有効日数と shrink_k で上の層へ縮める",
#     "上の層に、自分自身が入ると自分を借りるので、自分を除いて求める(leave-one-out)"
#   ],
#   "引数": {"x": "履歴の損益", "act": "稼働", "policy": "方針", "meta": "method/symbol/assetの配列"},
#   "戻り値": {"score": "素点(0以上)"}
# }
def _pool_scores(x, act, policy, meta) -> np.ndarray:
    n = x.shape[1]
    if meta is not None and "axes" in meta:
        # 任意の群の軸と階層の順序(groups/pooling.py)。従来の method/symbol/asset だけの meta は、下の既存の実装のまま
        from fx_trader.groups.pooling import pool_scores_axes

        return pool_scores_axes(x, act, policy, meta)
    if meta is None:
        raise ValueError("pool方式には、手法・銘柄・商品群の情報(with_meta)が要ります")
    dw = decay_weights(len(x), policy.halflife_days)
    m = np.zeros(n)
    v = np.zeros(n)
    ne = np.zeros(n)
    for j in range(n):
        a = act[:, j]
        if a.sum() >= 3:
            mj, sj, nj = _wstats(x[a, j], dw[a])
            m[j], v[j], ne[j] = mj, sj**2, nj
    k = policy.shrink_k

    def mean_of(idx, j):
        idx = [i for i in idx if i != j and ne[i] > 0]
        if not idx:
            return None
        w = ne[idx]
        return (
            float((w * m[idx]).sum() / w.sum()),
            float((w * v[idx]).sum() / w.sum()),
            float(w.sum()),
        )

    method, symbol, asset = meta["method"], meta["symbol"], meta["asset"]
    out = np.zeros(n)
    allidx = list(range(n))
    for j in range(n):
        if ne[j] < policy.min_active * 0.5:
            continue
        g = mean_of(allidx, j) or (m[j], v[j], 0.0)
        a_idx = [i for i in allidx if asset[i] == asset[j]]
        ga = mean_of(a_idx, j)
        pa = (
            g
            if ga is None
            else (
                (ga[2] * ga[0] + k * g[0]) / (ga[2] + k),
                (ga[2] * ga[1] + k * g[1]) / (ga[2] + k),
            )
        )
        base = pa[:2] if len(pa) == 3 else pa
        parents = []
        for key in (method, symbol):
            idx = [i for i in a_idx if key[i] == key[j]]
            gm = mean_of(idx, j)
            if gm is not None:
                parents.append(
                    (
                        (gm[2] * gm[0] + k * base[0]) / (gm[2] + k),
                        (gm[2] * gm[1] + k * base[1]) / (gm[2] + k),
                    )
                )
        if parents:
            pm = float(np.mean([p[0] for p in parents]))
            pv = float(np.mean([p[1] for p in parents]))
        else:
            pm, pv = base
        mm = (ne[j] * m[j] + k * pm) / (ne[j] + k)
        vv = (ne[j] * v[j] + k * pv) / (ne[j] + k)
        if vv > 1e-12 and mm > 0 and mm / vv**0.5 >= policy.min_sharpe:
            out[j] = mm / vv
    return out


# {
#   "責務": {"eb_topk_weights": "流れが多い時の選びの多重性を抑える上位k追従。各流れのシャープを仲間(系統)の平均へ縮め、候補数に応じた厳しさ(√(2ln N)×標準誤差)を引いて、正の流れだけを上位k本持つ"},
#   "引数": {"x": "直近の日損益(日×流れ)", "act": "稼働(日×流れ)", "groups": "流れごとの仲間名", "policy": "方針(halflife_days, min_active, top_k, shrink_k)"},
#   "戻り値": {"w": "重み(上位k本だけ1、他は0)"}
# }
def eb_topk_weights(x, act, groups, policy) -> np.ndarray:
    n = x.shape[1]
    dw = decay_weights(len(x), policy.halflife_days)
    sh = np.zeros(n)
    se = np.full(n, np.inf)
    ok = np.zeros(n, dtype=bool)
    for j in range(n):
        a = act[:, j]
        if a.sum() < policy.min_active:
            continue
        m, sd, ne = _wstats(x[a, j], dw[a])
        if sd > 1e-9:
            sh[j] = m / sd
            se[j] = 1.0 / max(ne, 1.0) ** 0.5
            ok[j] = True
    if ok.sum() == 0:
        return np.zeros(n)
    g = np.asarray(groups)
    shrunk = np.zeros(n)
    for name in np.unique(g[ok]):
        idx = ok & (g == name)
        prior = sh[idx].mean()  # 仲間の平均(同じ系統の流れは似た優位を持つ、という事前)
        k = policy.shrink_k
        ne = 1.0 / np.maximum(se[idx], 1e-9) ** 2
        shrunk[idx] = (ne * sh[idx] + k * prior) / (ne + k)
    pen = (2.0 * np.log(max(ok.sum(), 2))) ** 0.5 * se  # 候補数に応じた、偶然の高成績の見積もり
    score = np.where(ok, shrunk - pen, -9.0)
    out = np.zeros(n)
    for i in np.argsort(-score)[: max(1, policy.top_k)]:
        if score[i] > 0:
            out[i] = 1.0
    return out
