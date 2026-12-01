# {
#   "責務": {"walkforward": "四半期ごとに再学習し(時間減衰つき)、次の四半期の日を予測する歩進の評価と、予測の質の指標(AUC・自信別の正解率・較正・荒い日の再現率と適合率・窓別・循環シフト検定)を出す"},
#   "補足": [
#     "学習に使うのは四半期の開始日より前の日だけ。標準化の平均・分散も学習期間だけで求める",
#     "時間減衰は、学習の各日に 0.5**(経過日数/半減期) の重みを付ける(半減期は項8の通り決め打ちにせず、並べて比べ、前半の成績で選んで後半で確かめる)",
#     "モデルは弱い正則化つきのロジスティック回帰(説明しやすさと過学習の少なさのため)。重い学習は4コアで他と競合するため使わない"
#   ]
# }
import numpy as np
from sklearn.linear_model import LogisticRegression


# {
#   "責務": {"auc": "順位和によるAUC(同点は平均順位)"},
#   "引数": {"y": "0/1", "p": "予測"}, "戻り値": {"auc": "AUC。片方のクラスが無ければNaN"}
# }
def auc(y, p):
    y = np.asarray(y).astype(bool)
    p = np.asarray(p, dtype=float)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p))
    sp = p[order]
    i = 0
    r = np.empty(len(p))
    while i < len(p):
        j = i
        while j + 1 < len(p) and sp[j + 1] == sp[i]:
            j += 1
        r[i : j + 1] = 0.5 * (i + j) + 1
        i = j + 1
    ranks[order] = r
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


# {
#   "責務": {"quarter_ids": "取引日の番号を、(年*4+四半期)の整数にする"},
#   "引数": {"days": "取引日"}, "戻り値": {"q": "四半期の整数"}
# }
def quarter_ids(days):
    d = np.asarray(days).astype("datetime64[D]")
    y = d.astype("datetime64[Y]").astype(int) + 1970
    m = d.astype("datetime64[M]").astype(int) % 12
    return y * 4 + m // 3


# {
#   "責務": {"walk_forward_logit": "四半期ごとに再学習する歩進のロジスティック回帰で、各日の確率を予測する"},
#   "処理": ["四半期の開始より前で、ラベルとXが有限な日を学習に使う", "学習期間の平均で標準化し、NaNは0(平均)にする", "重みは半減期で減衰させる", "学習日数が min_train 未満の四半期は予測しない(NaN)"],
#   "引数": {"X": "日×特徴", "y": "0/1(欠けはNaN)", "days": "取引日", "half_life": "半減期(日)。0以下なら減衰なし", "min_train": "最低の学習日数", "C": "正則化の強さ", "max_train_days": "学習に使う最長の過去日数(0なら無制限)"},
#   "戻り値": {"p": "各日の予測確率(予測できない日はNaN)"}
# }
def walk_forward_logit(X, y, days, half_life: float = 180.0, min_train: int = 250, C: float = 0.3, max_train_days: int = 0):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    days = np.asarray(days)
    q = quarter_ids(days)
    p = np.full(len(days), np.nan)
    for qq in np.unique(q):
        te = np.where(q == qq)[0]
        start = days[te[0]]
        tr = np.where((days < start) & np.isfinite(y))[0]
        if max_train_days:
            tr = tr[days[tr] >= start - max_train_days]
        if len(tr) < min_train or len(np.unique(y[tr])) < 2:
            continue
        mu = np.nanmean(X[tr], axis=0)
        sd = np.nanstd(X[tr], axis=0)
        mu = np.where(np.isfinite(mu), mu, 0.0)
        sd = np.where(np.isfinite(sd) & (sd > 1e-12), sd, 1.0)
        Z = np.nan_to_num((X - mu) / sd, nan=0.0)
        Z = np.clip(Z, -6, 6)
        w = 0.5 ** ((start - days[tr]) / half_life) if half_life > 0 else np.ones(len(tr))
        m = LogisticRegression(C=C, max_iter=200)
        m.fit(Z[tr], y[tr].astype(int), sample_weight=w * len(w) / w.sum())
        p[te] = m.predict_proba(Z[te])[:, 1]
    return p


# {
#   "責務": {"calibration": "較正の指標(Brier・ECE(10分割)・傾き)を返す。傾きは logit(p) に対する実際の率のロジスティック回帰の係数(1が理想)"},
#   "引数": {"y": "0/1", "p": "予測確率"}, "戻り値": {"brier": "Brier", "ece": "ECE", "slope": "傾き"}
# }
def calibration(y, p):
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), 1e-4, 1 - 1e-4)
    brier = float(np.mean((p - y) ** 2))
    bins = np.minimum((p * 10).astype(int), 9)
    ece = 0.0
    for b in range(10):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    slope = float("nan")
    if 0 < y.sum() < len(y):
        lg = np.log(p / (1 - p))
        try:
            slope = float(LogisticRegression(C=1e6, max_iter=200).fit(lg.reshape(-1, 1), y.astype(int)).coef_[0, 0])
        except Exception:
            pass
    return {"brier": brier, "ece": float(ece), "slope": slope}


# {
#   "責務": {"top_precision": "予測確率の上位k割に絞った時の、実際の陽性率(適合率)と、全陽性のうち拾えた割合(再現率)"},
#   "引数": {"y": "0/1", "p": "予測", "frac": "上位の割合(0〜1)"}, "戻り値": {"precision": "適合率", "recall": "再現率", "lift": "適合率/基準率"}
# }
def top_precision(y, p, frac):
    y = np.asarray(y, dtype=float)
    k = max(1, int(round(len(y) * frac)))
    idx = np.argsort(-np.asarray(p), kind="mergesort")[:k]
    prec = float(y[idx].mean())
    return {"precision": prec, "recall": float(y[idx].sum() / max(1.0, y.sum())), "lift": prec / max(1e-9, float(y.mean()))}


# {
#   "責務": {"shift_test": "予測を日の並びで循環シフトした時のAUCの分布と比べた、片側p値(自己相関のある日付でも使える)"},
#   "引数": {"y": "0/1", "p": "予測", "runs": "シフトの回数", "min_shift": "最小のずらし(日)", "seed": "乱数"}, "戻り値": {"p": "p値"}
# }
def shift_test(y, p, runs: int = 300, min_shift: int = 30, seed: int = 0):
    y = np.asarray(y)
    p = np.asarray(p)
    obs = auc(y, p)
    if not np.isfinite(obs) or len(y) < 3 * min_shift:
        return float("nan")
    rng = np.random.default_rng(seed)
    cnt = 0
    for _ in range(runs):
        s = int(rng.integers(min_shift, len(y) - min_shift))
        if auc(y, np.roll(p, s)) >= obs:
            cnt += 1
    return (cnt + 1) / (runs + 1)


# {
#   "責務": {"evaluate_binary": "予測の質を、全期間・前半・後半・直近90/180/365日の窓で、AUC・較正・上位k割の適合率・自信別の正解率で並べる"},
#   "引数": {"y": "0/1(NaNは除く)", "p": "予測(NaNは除く)", "days": "取引日"},
#   "戻り値": {"rows": "窓名→指標の辞書", "p_shift": "全期間の循環シフト検定のp"}
# }
def evaluate_binary(y, p, days):
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    days = np.asarray(days)
    ok = np.isfinite(y) & np.isfinite(p)
    y, p, days = y[ok], p[ok], days[ok]
    n = len(y)
    out = {}
    if n == 0:
        return {"rows": {}, "p_shift": float("nan")}
    wins = {"all": slice(0, n), "h1": slice(0, n // 2), "h2": slice(n // 2, n)}
    for w in (90, 180, 365):
        wins[f"r{w}"] = days >= days[-1] - w + 1
    for name, sl in wins.items():
        yy, pp = y[sl], p[sl]
        if len(yy) < 20:
            continue
        row = {"n": int(len(yy)), "base": float(yy.mean()), "auc": auc(yy, pp), **calibration(yy, pp)}
        for f in (0.5, 0.2, 0.1):
            row[f"prec{int(f*100)}"] = top_precision(yy, pp, f)["precision"]
        row["acc_pred"] = float(((pp > 0.5) == (yy > 0.5)).mean())
        row["rec_thr"] = float(((pp > 0.5) & (yy > 0.5)).sum() / max(1, (yy > 0.5).sum()))
        row["prec_thr"] = float(((pp > 0.5) & (yy > 0.5)).sum() / max(1, (pp > 0.5).sum()))
        out[name] = row
    return {"rows": out, "p_shift": shift_test(y, p)}
