# {
#   "責務": {
#     "day_prob": "『今日の合計が正になる確率』を毎日出し(裾の重いStudent-t)、等温回帰かPlattで較正し、確率が低い日は見送る効果を測る部品"
#   },
#   "補足": [
#     "第t日の確率は、第t日より前の日損益と、第t日の場面(任意)だけから出す。較正も過去の(確率, 結果)だけで当てはめる(未来を使わない)",
#     "裾の重さ(自由度)は、減衰つきの尖度から決める(3〜30)。正規近似より、荒い日の負けを重く見る",
#     "見送りの効果は、確率の閾値ごとの日勝率・建てた日の割合・平均損益で見る(日勝率だけで判断しない: 項9)"
#   ]
# }
import math

import numpy as np

from fx_trader.integration.weighting import decay_weights


# {
#   "責務": {"_betacf": "不完全ベータ関数の連分数(Lentz法)"}, "引数": {"a": "形", "b": "形", "x": "0〜1"}, "戻り値": {"v": "連分数の値"}
# }
def _betacf(a, b, x):
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 200):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = d if abs(d) > tiny else tiny
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = d if abs(d) > tiny else tiny
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-14:
            break
    return h


# {
#   "責務": {"t_cdf": "Student-tの累積分布(scipyに頼らない)"},
#   "引数": {"x": "値", "df": "自由度"}, "戻り値": {"p": "P(T<=x)"}
# }
def t_cdf(x: float, df: float) -> float:
    z = df / (df + x * x)
    a, b = df / 2.0, 0.5
    if z <= 0.0:
        ib = 0.0
    else:
        lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        front = math.exp(lbeta + a * math.log(z) + b * math.log(1 - z + 1e-300))
        ib = (
            front * _betacf(a, b, z) / a
            if z < (a + 1) / (a + b + 2)
            else 1 - front * _betacf(b, a, 1 - z) / b
        )
    tail = 0.5 * ib
    return 1.0 - tail if x > 0 else tail


# {
#   "責務": {"fit_t": "減衰つきの日損益から、位置・尺度・自由度を出す(モーメント法。自由度は尖度から)"},
#   "引数": {"v": "日損益", "w": "減衰の重み"},
#   "戻り値": {"loc,scale,df": "位置、尺度(標準偏差ではなくt分布の尺度)、自由度。日数不足ならNone"}
# }
def fit_t(v, w):
    sw = w.sum()
    if len(v) < 10 or sw <= 0:
        return None
    m = float((w * v).sum() / sw)
    var = float((w * (v - m) ** 2).sum() / sw)
    if var <= 1e-12:
        return None
    k4 = float((w * (v - m) ** 4).sum() / sw) / var**2  # 尖度
    df = 4.0 + 6.0 / (k4 - 3.0) if k4 > 3.05 else 30.0
    df = float(np.clip(df, 3.0, 30.0))
    scale = math.sqrt(var * (df - 2.0) / df)
    return m, scale, df


# {
#   "責務": {"raw_day_prob": "毎日の『合計が正になる確率』を、直前までの日損益から出す(裾の重いt分布)"},
#   "処理": [
#     "第t日は、第t日より前の稼働日の損益を、半減期つきの重みでtへ当てはめる",
#     "位置は平均を、有効日数で0へ縮めた値。場面(ctx)がある時は、同じ場面の日の平均へ、件数に応じて縮めて寄せる",
#     "確率 = 1 - T_df(-位置/尺度)"
#   ],
#   "引数": {"pnl": "日損益", "active": "稼働の印", "ctx": "日ごとの場面(任意)", "halflife": "半減期(日)", "min_days": "最低の過去日数", "shrink_k": "平均を0へ縮める有効日数", "ctx_k": "場面別の平均を全体へ縮める日数"},
#   "戻り値": {"p": "確率(長さ=日数。判定できない日はnan)"}
# }
def raw_day_prob(pnl, active, ctx=None, halflife=45.0, min_days=20, shrink_k=10.0, ctx_k=20.0):
    pnl = np.asarray(pnl, dtype=float)
    act = np.asarray(active, dtype=bool)
    n = len(pnl)
    p = np.full(n, np.nan)
    for t in range(n):
        a = act[:t]
        if a.sum() < min_days:
            continue
        v = pnl[:t][a]
        w = decay_weights(t, halflife)[a]
        fit = fit_t(v, w)
        if fit is None:
            continue
        m, scale, df = fit
        ne = w.sum() ** 2 / (w**2).sum()
        if ctx is not None and ctx[t] != 0:
            same = np.asarray(ctx[:t])[a] == ctx[t]
            if same.sum() >= 3:
                ws = w[same]
                mc = float((ws * v[same]).sum() / ws.sum())
                nc = float(ws.sum() ** 2 / (ws**2).sum())
                m = (nc * mc + ctx_k * m) / (nc + ctx_k)
        m *= ne / (ne + shrink_k)
        p[t] = 1.0 - t_cdf(-m / scale, df)
    return p


# {
#   "責務": {"_pav": "等温回帰(PAV)。確率が上がるほど結果の率が下がらない階段関数を当てはめる"},
#   "引数": {"x": "予測確率(昇順にしてから渡す)", "y": "結果(0/1)"}, "戻り値": {"fit": "各xに対する単調な推定値"}
# }
def _pav(y):
    vals, cnts = [], []
    for yi in y:
        vals.append(float(yi))
        cnts.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v = (vals[-2] * cnts[-2] + vals[-1] * cnts[-1]) / (cnts[-2] + cnts[-1])
            c = cnts[-2] + cnts[-1]
            vals[-2:], cnts[-2:] = [v], [c]
    return np.repeat(vals, cnts)


# {
#   "責務": {"_platt": "Platt較正(ロジスティック回帰、確率のlogitに対して 傾き・切片を当てはめる)。ニュートン法、弱い正則化つき"},
#   "引数": {"p": "予測確率", "y": "結果"}, "戻り値": {"a,b": "logit(q)=a*logit(p)+b の係数"}
# }
def _platt(p, y):
    pc = np.clip(p, 0.01, 0.99)
    x = np.log(pc / (1 - pc))
    a, b = 1.0, 0.0
    for _ in range(200):
        q = 1 / (1 + np.exp(-np.clip(a * x + b, -30, 30)))
        g = np.array([((q - y) * x).sum() + 0.1 * (a - 1.0), (q - y).sum()])
        s = q * (1 - q) + 1e-9
        h = np.array([[(s * x * x).sum() + 0.1, (s * x).sum()], [(s * x).sum(), s.sum()]])
        step = np.linalg.solve(h + 1e-9 * np.eye(2), g)
        step = step * min(
            1.0, 0.3 / (np.abs(step).max() + 1e-12)
        )  # 1回の更新を抑える(飽和域での発散を防ぐ)
        a, b = a - step[0], b - step[1]
        if np.abs(step).max() < 1e-8:
            break
    return float(a), float(b)


# {
#   "責務": {"walk_forward_calibrate": "予測確率を、過去の(確率, 結果)だけで較正して返す(第t日の較正は第t-1日までで当てはめる)"},
#   "引数": {"p": "予測確率(nan可)", "y": "結果(0/1。nanの日は使わない)", "method": "iso(等温回帰)/platt/none", "min_n": "最低の件数", "refit": "何日ごとに当てはめ直すか"},
#   "戻り値": {"q": "較正後の確率(当てはめられない日は元の確率)"}
# }
def walk_forward_calibrate(p, y, method="iso", min_n=60, refit=10):
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    q = p.copy()
    if method == "none":
        return q
    model = None
    for t in range(len(p)):
        if t % refit == 0:
            ok = np.isfinite(p[:t]) & np.isfinite(y[:t])
            if ok.sum() >= min_n:
                pp, yy = p[:t][ok], y[:t][ok]
                if method == "platt":
                    model = ("platt", *_platt(pp, yy))
                else:
                    o = np.argsort(pp, kind="stable")
                    model = ("iso", pp[o], _pav(yy[o]))
        if model is None or not np.isfinite(p[t]):
            continue
        if model[0] == "platt":
            pt = min(max(p[t], 0.01), 0.99)
            z = model[1] * math.log(pt / (1 - pt)) + model[2]
            q[t] = 1 / (1 + math.exp(-max(min(z, 30.0), -30.0)))
        else:
            xs, fy = model[1], model[2]
            i = np.searchsorted(xs, p[t])
            lo, hi = max(i - 1, 0), min(i, len(xs) - 1)
            q[t] = 0.5 * (fy[lo] + fy[hi])
            q[t] = min(max(q[t], 0.01), 0.99)  # 階段の0・1を避ける
    return q


# {
#   "責務": {"calibration_metrics": "較正の指標を出す(Brier、ECE、較正の傾き、基準のBrier)"},
#   "引数": {"p": "予測確率", "y": "結果(0/1)", "bins": "ECEの区間数"},
#   "戻り値": {"m": "n、brier、brier_base(常に平均の率を出した時)、ece、slope(logit(p)への回帰の傾き。1が理想)、mean_p、base_rate"}
# }
def calibration_metrics(p, y, bins=10):
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(p) & np.isfinite(y)
    p, y = p[ok], y[ok]
    n = len(p)
    if n < 20:
        return {"n": n}
    br = float(((p - y) ** 2).mean())
    base = float(y.mean())
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    ece = sum(
        (idx == b).sum() / n * abs(p[idx == b].mean() - y[idx == b].mean())
        for b in range(bins)
        if (idx == b).any()
    )
    pc = np.clip(p, 1e-4, 1 - 1e-4)
    x = np.log(pc / (1 - pc))
    float(
        np.polyfit(x, y, 1)[0] * 4.0
    ) if x.std() > 1e-9 else 0.0  # 線形確率の傾きを、logit尺度の目安にそろえる
    a, _ = _platt(pc, y) if x.std() > 1e-9 else (0.0, 0.0)
    return {"n": n, "brier": br, "brier_base": float(((base - y) ** 2).mean()), "ece": float(ece),
            "slope": a, "mean_p": float(p.mean()), "base_rate": base}  # fmt: skip


# {
#   "責務": {"skip_effect": "確率が閾値未満の日を見送った時の、建てた日の日勝率・割合・平均損益・最悪の日を返す"},
#   "引数": {"pnl": "日損益", "active": "稼働の印", "q": "較正後の確率", "thresholds": "閾値の一覧"},
#   "戻り値": {"rows": "[{thr, days, kept_frac, win, mean_bp, worst_bp}]。確率が出ない日は対象外"}
# }
def skip_effect(pnl, active, q, thresholds=(0.0, 0.5, 0.6, 0.7, 0.8, 0.9)):
    pnl = np.asarray(pnl, dtype=float)
    ok = np.asarray(active, dtype=bool) & np.isfinite(q)
    rows = []
    for thr in thresholds:
        k = ok & (q >= thr)
        if k.sum() == 0:
            rows.append({"thr": thr, "days": 0})
            continue
        x = pnl[k]
        rows.append({"thr": thr, "days": int(k.sum()), "kept_frac": float(k.sum() / ok.sum()), "win": float((x > 0).mean()),
                     "mean_bp": float(x.mean()), "worst_bp": float(x.min())})  # fmt: skip
    return rows
