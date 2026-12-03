# {
#   "責務": {
#     "context_weights": "前日までの特徴(ボラ・直近の勝ち負け・流れの相関)と多軸の信頼から、流れごとの翌日の強さを予測し、条件つきの重みを返す"
#   },
#   "補足": [
#     "設計は docs/features/stream-integration.md の「条件つきの重み」",
#     "第t日の重みは、第t日より前の損益だけから決まる(後の行を書き換えても前の重みは変わらない。テストで確認)",
#     "多軸の信頼は reliability_axes.py の軸(的中率・大失敗率・損失の偏り・劣化・独立性)を、流れの日損益から逐次に近似したもの",
#     "予測は全流れで共通の小さな線形モデル(リッジ)。流れごとに別の係数を持たないので、数千本から選んでも選びの多重性が小さい"
#   ]
# }
from dataclasses import dataclass, field

import numpy as np

AXIS_FEATURES = ("zL", "drift", "hit", "bigfail", "lossshare", "resid")
CONTEXT_FEATURES = (
    "vol_ratio",
    "streak",
    "lastz",
    "corr",
    "mkt_vol",
    "zL*vol_ratio",
    "zL*streak",
    "zL*mkt_vol",
    "zL*corr",
    "zL*lastz",
    "drift*vol_ratio",
)
ALL_FEATURES = AXIS_FEATURES + CONTEXT_FEATURES


# {
#   "責務": {"CtxPolicy": "条件つきの重みの設定。結果を見る前に固定した既定値を持つ"},
#   "フィールド": {
#     "features": "使う特徴の名前(定数項は常に入る)",
#     "top_m": "重みを持たせる上位の本数",
#     "cap": "1本あたりの重みの上限",
#     "min_active": "直近60日の稼働日がこれ未満の流れは候補にしない",
#     "min_count": "減衰つきの稼働日数がこれ未満の流れは候補にしない",
#     "train_halflife": "予測モデルの学習の半減期(日)",
#     "ridge": "リッジの強さ(重みの合計に対する割合)",
#     "warm_rows": "学習に使った行がこれ未満の間は建てない",
#     "threshold": "予測の強さ(標準化した翌日の損益)がこれ以下の流れは持たない",
#     "gate": "Trueなら、予測の合計が小さい日は建てる量を縮める(見送りの連続化)",
#     "gate_ref": "gate時、予測の加重平均がこの値で建玉が1になる"
#   }
# }
@dataclass(frozen=True)
class CtxPolicy:
    features: tuple[str, ...] = ALL_FEATURES
    top_m: int = 20
    cap: float = 0.2
    min_active: int = 10
    min_count: float = 15.0
    train_halflife: float = 180.0
    ridge: float = 0.05
    warm_rows: int = 3000
    threshold: float = 0.0
    gate: bool = False
    gate_ref: float = 0.10
    calib: bool = False
    act_prob: bool = False
    extra: dict = field(default_factory=dict)


# {
#   "責務": {"_cap_normalize": "重みの合計を1にし、1本の上限を超えた分を他へ配り直す"},
#   "引数": {"w": "0以上の素の重み", "cap": "1本の上限"},
#   "戻り値": ["合計1(上限の都合で1にできない時は上限いっぱい)の重み"]
# }
def _cap_normalize(w: np.ndarray, cap: float) -> np.ndarray:
    out = np.zeros_like(w)
    free = w > 0
    left = 1.0
    for _ in range(50):
        if not free.any() or left <= 1e-12:
            break
        raw = w * free
        s = raw.sum()
        if s <= 0:
            break
        cand = raw / s * left
        over = cand > cap
        if not over.any():
            out[free] += cand[free]
            break
        out[over & free] = cap
        left -= cap * float((over & free).sum())
        free = free & ~over
    return out


# {
#   "責務": {"context_weights": "日ごとの重み行列と、予測の診断を返す(第t日の重みは第t日より前の損益だけから)"},
#   "処理": [
#     "流れごとに、減衰つきの平均・標準偏差・的中率・大失敗率・損失の偏り・短期の平均を持つ",
#     "前日までの特徴(多軸の信頼と、ボラ・直近の勝ち負け・流れの相関の条件)を作る",
#     "共通のリッジを、過去の(特徴, 翌日の標準化した損益)で学習し、各流れの強さを予測する",
#     "予測が正の上位top_m本を、強さ÷変動に比例して配る(上限cap)",
#     "その日の損益が分かってから、その日の行を学習に足す"
#   ],
#   "引数": {"pnl": "日x流れの損益(bp)", "active": "稼働の印", "policy": "設定"},
#   "戻り値": {"W": "日x流れの重み", "pred": "予測の強さ(日x流れ。候補外はnan)", "diag": "較正用の(予測, 実現の標準化した損益)の配列の辞書"},
#   "補足": ["流れの損益は、稼働しない日は0として渡す"]
# }
def context_weights(pnl: np.ndarray, active: np.ndarray, policy: CtxPolicy | None = None):
    policy = policy or CtxPolicy()
    T, N = pnl.shape
    names = list(policy.features)
    unknown = [n for n in names if n not in ALL_FEATURES]
    if unknown:
        raise ValueError(f"未知の特徴: {unknown}")
    K = len(names) + 1
    hl = lambda h: 0.5 ** (1.0 / h)  # noqa: E731
    lL, lS, lV, lK, lC = hl(60), hl(10), hl(3), hl(2), hl(30)
    lTrain = hl(policy.train_halflife)
    # 流れごとの状態
    nL = np.zeros(N)
    s1 = np.zeros(N)
    s2 = np.zeros(N)
    a1 = np.zeros(N)
    h1 = np.zeros(N)
    bf = np.zeros(N)
    d1 = np.zeros(N)
    nS = np.zeros(N)
    s1S = np.zeros(N)
    nV = np.zeros(N)
    aV = np.zeros(N)
    nK = np.zeros(N)
    sK = np.zeros(N)
    cz = np.zeros(N)
    czz = np.zeros(N)
    czb = np.zeros(N)
    cn = 0.0
    cb = cbb = 0.0
    bookL = 0.0
    bookN = 0.0
    absb_s = absb_l = 1e-9
    lastz = np.zeros(N)
    lastact = np.zeros(N)
    dS = dL = 0.0
    nS2 = np.zeros(N)
    nL2 = np.zeros(N)
    AtA = np.zeros((4, 4))
    Aty = np.zeros(4)
    Spy = Spp = 0.0
    # 直近60日の稼働日数
    cum = np.vstack([np.zeros((1, N)), np.cumsum(active.astype(np.float32), axis=0)])
    XtX = np.zeros((K, K))
    Xty = np.zeros(K)
    wsum = 0.0
    rows = 0.0
    W = np.zeros((T, N))
    pred = np.full((T, N), np.nan, dtype=np.float32)
    zs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for t in range(T):
        lo = max(0, t - 60)
        c60 = cum[t] - cum[lo]
        mu = np.divide(s1, nL, out=np.zeros(N), where=nL > 0)
        var = np.divide(s2, nL, out=np.zeros(N), where=nL > 0) - mu**2
        sd = np.sqrt(np.maximum(var, 1e-6))
        sd = np.maximum(sd, 0.05 * np.divide(a1, nL, out=np.zeros(N), where=nL > 0) + 1e-6)
        shrink = nL / (nL + 20.0)
        zL = np.clip(mu / sd, -3, 3) * shrink
        muS = np.divide(s1S, nS, out=np.zeros(N), where=nS > 0)
        drift = np.clip((muS - mu) / sd, -3, 3) * shrink
        hit = np.divide(h1, nL, out=np.full(N, 0.5), where=nL > 0) - 0.5
        bigfail = np.clip(np.divide(bf, nL, out=np.zeros(N), where=nL > 0) / 0.05 - 1, -1, 3)
        lossshare = np.divide(-d1, a1, out=np.full(N, 0.5), where=a1 > 0) - 0.5
        absL = np.divide(a1, nL, out=np.zeros(N), where=nL > 0)
        absV = np.divide(aV, nV, out=np.zeros(N), where=nV > 0)
        vol_ratio = np.clip(np.log((absV + 1e-3) / (absL + 1e-3)), -2, 2)
        streak = np.divide(sK, nK, out=np.zeros(N), where=nK > 0)
        # 流れの相関: 全体の平均の流れとの減衰つき相関
        if cn > 1e-9:
            mz, mb = cz / cn, cb / cn
            covzb = czb / cn - mz * mb
            vz = np.maximum(czz / cn - mz**2, 1e-9)
            vb = max(cbb / cn - mb**2, 1e-9)
            corr = np.clip(covzb / np.sqrt(vz * vb), -1, 1)
        else:
            corr = np.zeros(N)
        bookmean = bookL / bookN if bookN > 0 else 0.0
        resid = zL - corr * np.clip(bookmean * 5, -3, 3)
        mkt_vol = float(np.clip(np.log((absb_s + 1e-3) / (absb_l + 1e-3)), -2, 2))
        feats = {
            "zL": zL, "drift": drift, "hit": hit, "bigfail": bigfail, "lossshare": lossshare,
            "resid": resid, "vol_ratio": vol_ratio, "streak": streak, "lastz": lastz,
            "corr": corr, "mkt_vol": np.full(N, mkt_vol),
            "zL*vol_ratio": zL * vol_ratio, "zL*streak": zL * streak,
            "zL*mkt_vol": zL * mkt_vol, "zL*corr": zL * corr, "zL*lastz": zL * lastz,
            "drift*vol_ratio": drift * vol_ratio,
        }  # fmt: skip
        F = np.empty((N, K))
        F[:, 0] = 1.0
        for k, name in enumerate(names):
            F[:, k + 1] = feats[name]
        FA = np.column_stack([np.ones(N), nS2 / max(dS, 1e-9), nL2 / max(dL, 1e-9), lastact])
        elig = (c60 >= policy.min_active) & (nL >= policy.min_count)
        if rows >= policy.warm_rows and elig.any():
            reg = policy.ridge * wsum / max(rows, 1.0)
            pen = np.eye(K) * reg * max(wsum, 1.0) / K
            pen[0, 0] = 0.0
            beta = np.linalg.solve(XtX + pen + 1e-9 * np.eye(K), Xty)
            z_hat = F @ beta
            z_raw = z_hat  # 較正の傾きは、割り引く前の予測と実現から作る
            if policy.calib:
                z_hat = z_hat * float(np.clip(Spy / Spp, 0.0, 1.0)) if Spp > 0 else z_hat * 0.0
            score = z_hat
            if policy.act_prob:
                bA = np.linalg.solve(AtA + 1e-6 * np.eye(4), Aty)
                p_act = np.clip(FA @ bA, 0.02, 1.0)
                score = z_hat * p_act
            idx = np.flatnonzero(elig)
            pred[t, idx] = z_raw[idx]
            cand = idx[score[idx] > policy.threshold]
            if cand.size:
                top = cand[np.argsort(-score[cand])[: policy.top_m]]
                raw = np.zeros(N)
                raw[top] = score[top] / sd[top]
                w = _cap_normalize(raw, policy.cap)
                if policy.gate:
                    avg = float((w * score).sum())
                    w = w * float(np.clip(avg / policy.gate_ref, 0.0, 1.0))
                W[t] = w
        # この日の損益が分かった後の更新
        p = pnl[t]
        a = active[t].astype(float)
        zt = np.clip(p / sd, -5, 5) * a
        # 学習の行(特徴は前日まで、目的は当日の標準化した損益)
        train = active[t] & elig
        if train.any():
            XtX *= lTrain
            Xty *= lTrain
            wsum *= lTrain
            rows *= lTrain
            Ft, yt = F[train], zt[train]
            XtX += Ft.T @ Ft
            Xty += Ft.T @ yt
            wsum += float(train.sum())
            rows += float(train.sum())
            pt = pred[t, train]
            ok = np.isfinite(pt)
            if ok.any():
                Spy = lTrain * Spy + float((pt[ok] * yt[ok]).sum())
                Spp = lTrain * Spp + float((pt[ok] ** 2).sum())
                zs.append(pt[ok])
                ys.append(yt[ok].astype(np.float32))
        # 稼働確率の学習: 候補に近い流れ(減衰つきの稼働が一定以上)の全行で、当日の稼働を当てる
        rowsA = nL >= policy.min_count
        if rowsA.any():
            AtA *= lTrain
            Aty *= lTrain
            AtA += FA[rowsA].T @ FA[rowsA]
            Aty += FA[rowsA].T @ a[rowsA]
        dS = lS * dS + 1.0
        dL = lL * dL + 1.0
        nS2 = lS * nS2 + a
        nL2 = lL * nL2 + a
        lastact = a
        win = (p > 0).astype(float) * a
        s1 = lL * s1 + a * p
        s2 = lL * s2 + a * p * p
        a1 = lL * a1 + a * np.abs(p)
        h1 = lL * h1 + win
        bf = lL * bf + a * (p < -2 * sd)
        d1 = lL * d1 + a * np.minimum(p, 0.0)
        nL = lL * nL + a
        s1S = lS * s1S + a * p
        nS = lS * nS + a
        aV = lV * aV + a * np.abs(p)
        nV = lV * nV + a
        sK = lK * sK + a * np.sign(p)
        nK = lK * nK + a
        lastz = np.clip(zt, -3, 3)
        # 全体の平均の流れ(稼働した流れの標準化した損益の平均)
        nact = a.sum()
        b = float(zt.sum() / nact) if nact > 0 else 0.0
        cz = lC * cz + zt
        czz = lC * czz + zt * zt
        czb = lC * czb + zt * b
        cn = lC * cn + 1.0
        cb = lC * cb + b
        cbb = lC * cbb + b * b
        bookL = lL * bookL + b
        bookN = lL * bookN + 1.0
        absb_s = lV * absb_s + abs(b) * (1 - lV)
        absb_l = lL * absb_l + abs(b) * (1 - lL)
    diag = {
        "pred": np.concatenate(zs) if zs else np.zeros(0, dtype=np.float32),
        "real": np.concatenate(ys) if ys else np.zeros(0, dtype=np.float32),
    }
    return W, pred, diag


# {
#   "責務": {"eligible_mask": "各日に候補になれる流れ(直近60日の稼働日が足りる)の印を返す。全方式で同じ候補を使うため"},
#   "引数": {"active": "稼働の印", "min_active": "直近60日の稼働日の下限"},
#   "戻り値": ["日x流れの真偽。第t日の印は第t日より前だけから"]
# }
def eligible_mask(active: np.ndarray, min_active: int = 10) -> np.ndarray:
    T, N = active.shape
    cum = np.vstack([np.zeros((1, N)), np.cumsum(active.astype(np.float32), axis=0)])
    out = np.zeros((T, N), dtype=bool)
    for t in range(T):
        out[t] = (cum[t] - cum[max(0, t - 60)]) >= min_active
    return out


# {
#   "責務": {"equal_weights": "候補を同じ重み(合計1)で持つ基準を返す"},
#   "引数": {"elig": "日x流れの候補の印"},
#   "戻り値": ["日x流れの重み"]
# }
def equal_weights(elig: np.ndarray) -> np.ndarray:
    n = elig.sum(axis=1, keepdims=True)
    return np.where(n > 0, elig / np.maximum(n, 1), 0.0)


# {
#   "責務": {"seq_topk_weights": "直前までの減衰つきシャープの上位k本を同じ重みで持つ基準(逐次、未来を使わない)を返す"},
#   "引数": {"pnl": "日x流れの損益", "active": "稼働の印", "elig": "候補の印", "k": "本数", "halflife": "半減期(日)"},
#   "戻り値": ["日x流れの重み"]
# }
def seq_topk_weights(pnl, active, elig, k: int, halflife: float = 60.0) -> np.ndarray:
    T, N = pnl.shape
    lam = 0.5 ** (1.0 / halflife)
    n = np.zeros(N)
    s1 = np.zeros(N)
    s2 = np.zeros(N)
    W = np.zeros((T, N))
    for t in range(T):
        mu = np.divide(s1, n, out=np.zeros(N), where=n > 0)
        sd = np.sqrt(np.maximum(np.divide(s2, n, out=np.zeros(N), where=n > 0) - mu**2, 1e-6))
        sh = mu / sd * n / (n + 20.0)
        ok = elig[t] & (sh > 0)
        if ok.any():
            idx = np.flatnonzero(ok)
            top = idx[np.argsort(-sh[idx])[:k]]
            W[t, top] = 1.0 / top.size
        a = active[t].astype(float)
        s1 = lam * s1 + a * pnl[t]
        s2 = lam * s2 + a * pnl[t] ** 2
        n = lam * n + a
    return W


# {
#   "責務": {"fixed_topk_weights": "評価の始まりより前の日だけでシャープの上位k本を選び、全期間同じ重みで持つ基準(事前に選ぶ単体の上位)を返す"},
#   "引数": {"pnl": "日x流れの損益", "active": "稼働の印", "split": "この行より前を選びに使う", "k": "本数", "min_days": "選びに要る稼働日", "min_active": "直近60日の稼働日の下限"},
#   "戻り値": ["日x流れの重み(split以降だけ非0)"]
# }
def fixed_topk_weights(
    pnl, active, split: int, k: int, min_days: int = 60, min_active: int = 10
) -> np.ndarray:
    T, N = pnl.shape
    recent = active[max(0, split - 60) : split].sum(
        axis=0
    )  # 直近60日の稼働日(候補の条件をほかの方式とそろえる)
    a = active[:split]
    p = pnl[:split]
    n = a.sum(axis=0)
    mu = np.divide(p.sum(axis=0), n, out=np.zeros(N), where=n > 0)
    sd = np.sqrt(
        np.maximum(np.divide((p**2).sum(axis=0), n, out=np.zeros(N), where=n > 0) - mu**2, 1e-6)
    )
    sh = np.where((n >= min_days) & (recent >= min_active), mu / sd, -np.inf)
    top = np.argsort(-sh)[:k]
    top = top[np.isfinite(sh[top])]
    W = np.zeros((T, N))
    if top.size:
        W[split:, top] = 1.0 / top.size
    return W
