# {
#   "責務": {
#     "gating": "流れ(手法×銘柄の日損益)ごとに『今日この流れは勝つか』を予測するゲートを、未来を使わない歩進で学習し、開く日だけ損益を採用する純粋関数の集まり"
#   },
#   "補足": [
#     "特徴の行tは、第t日より前(t-1日まで)の情報だけで作ります。カレンダー・指標日は事前に分かるので当日の値を使えます",
#     "ゲートの評価は、学習に使わない将来の期間(歩進の次の窓)だけで行います。閉じた日の損益は0(稼働なし)です",
#     "ゲートなしより良く見えても、ゲートが『負ける流れを閉じただけ』なら技量ではありません。同じ開く割合のランダムなゲート(日をずらしたゲート)との差(技量 skill)を別に出します",
#     "試した数(流れ×再学習×候補)を数えて返します。Benjamini-Hochberg(FDR)の補正は bh_fdr です"
#   ]
# }
from __future__ import annotations

from dataclasses import dataclass, field
from statistics import NormalDist

import numpy as np

_ND = NormalDist()
# 曜日の次元(月〜日)、特徴の名前の並び(own_features/calendar_features/book_features の順)
OWN_NAMES = (
    "own_m5", "own_m20", "own_m60", "own_win20", "own_win60", "own_sd20", "own_sd60",
    "own_streak", "own_last", "own_act20", "own_t60", "own_dd60",
)  # fmt: skip
CAL_NAMES = ("wd0", "wd1", "wd2", "wd3", "wd4", "wd5", "mend", "mstart", "msin", "mcos")


# {
#   "責務": {"decay_weights": "新しいほど重い(半減期つき)重みを返す。最後が1"},
#   "引数": {"age_days": "各行の古さ(日)", "halflife": "半減期(日)"},
#   "戻り値": {"w": "重み(0より大きい)"}
# }
def decay_weights(age_days, halflife: float) -> np.ndarray:
    return 0.5 ** (np.asarray(age_days, dtype=float) / max(halflife, 1e-9))


# {
#   "責務": {"_trail": "第t日の値 = 第t日より前のw日の合計(窓が足りない先頭は、あるだけ)"},
#   "引数": {"x": "日の配列", "w": "窓の日数"},
#   "戻り値": {"s": "長さ同じの合計"}
# }
def _trail(x: np.ndarray, w: int) -> np.ndarray:
    c = np.concatenate([[0.0], np.cumsum(x)])
    t = np.arange(len(x))
    return c[t] - c[np.maximum(t - w, 0)]


# {
#   "責務": {"own_features": "その流れ自身の、直近の成績の特徴(直近5・20・60日の平均・勝率・連敗・変動など)を、前日までの情報で作る"},
#   "引数": {"pnl": "日損益(bp)", "active": "取引があった日"},
#   "戻り値": {"X": "日×OWN_NAMES の特徴(窓が短い先頭は0に近い値)"}
# }
def own_features(pnl, active) -> np.ndarray:
    p = np.asarray(pnl, dtype=float)
    a = np.asarray(active, dtype=bool)
    p = np.where(a, p, 0.0)
    win = (p > 0).astype(float)
    n = len(p)
    f = {}
    for w in (5, 20, 60):
        f[f"m{w}"] = _trail(p, w) / w
    for w in (20, 60):
        na = np.maximum(_trail(a.astype(float), w), 1.0)
        f[f"win{w}"] = _trail(win, w) / na
        m1 = _trail(p, w) / w
        f[f"sd{w}"] = np.sqrt(np.maximum(_trail(p * p, w) / w - m1 * m1, 0.0))
    f["act20"] = _trail(a.astype(float), 20) / 20
    f["t60"] = f["m60"] / (f["sd60"] / np.sqrt(60) + 1e-9)
    streak = np.zeros(n)
    last = np.zeros(n)
    run, lastv = 0.0, 0.0
    for t in range(n):
        streak[t], last[t] = run, lastv
        if a[t]:
            run = run + 1 if p[t] < 0 else 0.0
            lastv = float(np.sign(p[t]))
    f["streak"], f["last"] = streak, last
    cs = np.cumsum(p)
    dd = np.zeros(n)
    for t in range(1, n):
        seg = cs[max(0, t - 60) : t]
        dd[t] = (seg.max() - seg[-1]) / (f["sd60"][t] + 1e-9) if len(seg) else 0.0
    f["dd60"] = dd
    return np.column_stack([f[k.removeprefix("own_")] for k in OWN_NAMES])


# {
#   "責務": {"calendar_features": "曜日・月末・月初・季節のカレンダー特徴(事前に分かるので当日の値)"},
#   "引数": {"days": "取引日の番号(1970-01-01を0)"},
#   "戻り値": {"X": "日×CAL_NAMES"}
# }
def calendar_features(days) -> np.ndarray:
    d = np.asarray(days, dtype=np.int64)
    dt = d.astype("datetime64[D]")
    month = dt.astype("datetime64[M]")
    dom = (dt - month.astype("datetime64[D]")).astype(int)
    dim = (
        (month + np.timedelta64(1, "M")).astype("datetime64[D]") - month.astype("datetime64[D]")
    ).astype(int)
    wd = (d + 3) % 7
    mnum = month.astype(int) % 12
    cols = [(wd == k).astype(float) for k in range(6)]
    cols += [(dom >= dim - 2).astype(float), (dom <= 1).astype(float)]
    cols += [np.sin(2 * np.pi * mnum / 12), np.cos(2 * np.pi * mnum / 12)]
    return np.column_stack(cols)


# {
#   "責務": {"book_features": "全流れの平均と、同じ群の他の流れの平均の特徴(前日まで)。ゲートの市場の場面の一部"},
#   "引数": {"pnl": "日×流れの損益", "active": "日×流れの稼働", "groups": "群の名前"},
#   "戻り値": {"shared": "全流れ共通の特徴(日×4)", "group_m20": "日×流れ: 自分を除いた同群の直近20日平均"}
# }
def book_features(pnl, active, groups):
    pnl = np.asarray(pnl, dtype=float)
    act = np.asarray(active, dtype=bool)
    nact = np.maximum(act.sum(1), 1)
    ew = np.where(act, pnl, 0.0).sum(1) / nact
    sd20 = np.sqrt(np.maximum(_trail(ew * ew, 20) / 20 - (_trail(ew, 20) / 20) ** 2, 0.0))
    sd120 = np.sqrt(np.maximum(_trail(ew * ew, 120) / 120 - (_trail(ew, 120) / 120) ** 2, 0.0))
    up = np.where(act, (pnl > 0).astype(float), 0.0).sum(1) / nact
    shared = np.column_stack(
        [_trail(ew, 5) / 5, _trail(ew, 20) / 20, sd20 / (sd120 + 1e-9), _trail(up, 5) / 5]
    )
    gm = np.zeros_like(pnl)
    gs = np.asarray(groups)
    p0 = np.where(act, pnl, 0.0)
    for g in np.unique(gs):
        idx = np.where(gs == g)[0]
        s = np.stack([_trail(p0[:, j], 20) / 20 for j in idx], axis=1)
        tot = s.sum(1, keepdims=True)
        gm[:, idx] = (tot - s) / max(len(idx) - 1, 1) if len(idx) > 1 else 0.0
    return shared, gm


# {
#   "責務": {"lag_series_features": "日次の市場の系列(前日までに分かる終値など)から、前日の動き・荒さの比の特徴を作る"},
#   "引数": {"close": "取引日にそろえた終値(欠けはNaN。前日までの値を渡す)", "level": "水準の系列ならTrue(VIXなど。水準÷直近120日平均を足す)"},
#   "戻り値": {"X": "日×(前日の対数収益, 荒さの比[直近5日÷直近60日の|収益|], 水準の比)"}
# }
def lag_series_features(close, level: bool = False) -> np.ndarray:
    c = np.asarray(close, dtype=float)
    c = _ffill(c)
    r = np.zeros(len(c))
    ok = (c[1:] > 0) & (c[:-1] > 0)
    r[1:][ok] = np.log(c[1:][ok] / c[:-1][ok])
    ar = np.abs(r)
    ratio = (_trail(ar, 5) / 5) / (_trail(ar, 60) / 60 + 1e-9)
    lev = c / (_trail(np.nan_to_num(c), 120) / 120 + 1e-9) if level else np.zeros(len(c))
    # 第t日の特徴は、前日(t-1)までの情報だけにする
    out = np.column_stack([r, ratio, lev])
    return np.vstack([np.zeros((1, 3)), out[:-1]])


# {
#   "責務": {"_ffill": "NaNを直前の値で埋める(先頭のNaNは残す)"},
#   "引数": {"x": "配列"}, "戻り値": {"y": "埋めた配列"}
# }
def _ffill(x: np.ndarray) -> np.ndarray:
    idx = np.where(np.isnan(x), 0, np.arange(len(x)))
    np.maximum.accumulate(idx, out=idx)
    return x[idx]


# {
#   "責務": {"GateConfig": "ゲートの歩進学習の設定"},
#   "フィールド": {
#     "refit_days": "再学習の間隔(日)。63=四半期、21=月", "min_rows": "学習に要る稼働日数", "halflife": "学習の重みの半減期(日)",
#     "inner_frac": "内側の検証に回す直近の割合", "min_open": "開く割合の下限", "open_qs": "閾値を決める時の閉じる割合の候補",
#     "min_z": "ゲートなしに対する内側の上積みのz(これ以上で採用)", "models": "比べるモデル(logit/gbm/stump)",
#     "soft": "Trueなら開閉でなく確率に応じた大きさ(0〜1)で採用する"
#   }
# }
@dataclass(frozen=True)
class GateConfig:
    refit_days: int = 63
    min_rows: int = 200
    halflife: float = 180.0
    inner_frac: float = 0.3
    min_open: float = 0.2
    open_qs: tuple[float, ...] = (0.15, 0.3, 0.45)
    min_z: float = 1.0
    models: tuple[str, ...] = ("logit", "gbm", "stump")
    soft: bool = False


# {
#   "責務": {"GateResult": "1本の流れのゲートの結果"},
#   "フィールド": {
#     "size": "日ごとの採用の大きさ(開=1、閉=0、soft時は0〜1)。学習前の日は0", "oos": "ゲートを評価できる日(最初の再学習以降)",
#     "chosen": "再学習ごとの選ばれた設定('off'=ゲートなし)", "trials": "試した候補の数"
#   }
# }
@dataclass
class GateResult:
    size: np.ndarray
    oos: np.ndarray
    chosen: list = field(default_factory=list)
    trials: int = 0


# {
#   "責務": {"_fit_score": "モデルを学習し、行列から得点(勝つ確率の大きさ)を返す関数を返す"},
#   "引数": {"kind": "logit/gbm/stump", "X": "学習の特徴", "y": "1=その日勝った", "pnl": "学習の損益", "w": "重み"},
#   "戻り値": {"score": "Xnew→得点の関数(大きいほど開く)"}
# }
def _fit_score(kind: str, X, y, pnl, w):
    if kind == "stump":
        # 全特徴×分位×向きを行列演算でまとめて評価し、開く割合が下限以上で、重みつきの損益の合計が最大の規則を選ぶ
        qs = np.array([0.2, 0.4, 0.6, 0.8])
        thr = np.quantile(X, qs, axis=0)
        pw = (w * pnl) / w.sum()
        best, bs = (0, 0.0, 1.0), -np.inf
        for qi in range(len(qs)):
            for sg in (1.0, -1.0):
                op = (sg * (X - thr[qi][None, :]) >= 0).astype(float)
                sc = pw @ op
                sc[op.mean(0) < 0.2] = -np.inf
                sc[np.ptp(X, axis=0) < 1e-12] = -np.inf
                f = int(np.argmax(sc))
                if sc[f] > bs:
                    bs, best = float(sc[f]), (f, float(thr[qi][f]), sg)
        f, thr_, sg = best
        return lambda Z: sg * (Z[:, f] - thr_)
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression

    if y.min() == y.max():
        c = float(y[0])
        return lambda Z: np.full(len(Z), c)
    if kind == "logit":
        mu = (w[:, None] * X).sum(0) / w.sum()
        sd = np.sqrt((w[:, None] * (X - mu) ** 2).sum(0) / w.sum()) + 1e-9
        m = LogisticRegression(C=0.1, max_iter=200)
        m.fit((X - mu) / sd, y, sample_weight=w)
        return lambda Z: m.decision_function((Z - mu) / sd)
    m = GradientBoostingClassifier(
        n_estimators=25,
        max_depth=2,
        learning_rate=0.1,
        subsample=0.8,
        min_samples_leaf=20,
        random_state=0,
    )
    m.fit(X, y, sample_weight=w)
    return lambda Z: m.decision_function(Z)


# {
#   "責務": {"_uplift_z": "開閉の上積み d=(開-1)×損益 の平均÷標準誤差(ゲートなしに対するz)"},
#   "引数": {"pnl": "損益", "op": "開いたか(0/1)"},
#   "戻り値": {"z": "z。分散が無ければ0"}
# }
def _uplift_z(pnl, op) -> float:
    d = (np.asarray(op, dtype=float) - 1.0) * np.asarray(pnl, dtype=float)
    s = d.std()
    return float(d.mean() / (s / np.sqrt(len(d)) + 1e-12)) if s > 1e-12 else 0.0


# {
#   "責務": {"_choose": "内側の歩進(学習の前70%で学び、後ろ30%で選ぶ)で、モデルと閾値を選ぶ。ゲートなし('off')も候補に入れる"},
#   "処理": ["各モデルをA(前)で学習し、B(後)の得点を、閉じる割合qの閾値で開閉に直し、ゲートなしに対する上積みのzを出す", "z>=min_z、開く割合>=min_open、B上のシャープがゲートなし以上、を満たす最大のzを採用。無ければ off"],
#   "引数": {"X": "学習の特徴", "pnl": "損益", "y": "勝ち", "w": "重み", "cfg": "設定"},
#   "戻り値": {"choice": "(モデル名, q, 閾値) か ('off',)", "n_trials": "試した候補数"}
# }
def _choose(X, pnl, y, w, cfg: GateConfig):
    n = len(pnl)
    k = int(n * (1 - cfg.inner_frac))
    if n - k < 40 or k < 60:
        return ("off",), 0
    a, b = slice(0, k), slice(k, n)
    best, bz, tr = ("off",), -np.inf, 0
    base_sd = pnl[b].std() + 1e-12
    base_sh = pnl[b].mean() / base_sd
    for kind in cfg.models:
        sc = _fit_score(kind, X[a], y[a], pnl[a], w[a])(X[b])
        qs = (0.0,) if kind == "stump" else cfg.open_qs
        for q in qs:
            thr = 0.0 if kind == "stump" else float(np.quantile(sc, q))
            op = sc >= thr
            tr += 1
            if op.mean() < cfg.min_open or op.all():
                continue
            g = pnl[b] * op
            sh = g.mean() / (g.std() + 1e-12)
            z = _uplift_z(pnl[b], op)
            if z >= cfg.min_z and sh >= base_sh and z > bz:
                best, bz = (kind, q, thr), z
    return best, tr


# {
#   "責務": {"walk_forward_gate": "1本の流れに、未来を使わない歩進でゲートを付ける(再学習ごとに、内側の歩進でモデルと閾値を選び直す)"},
#   "処理": [
#     "再学習の日rごとに、r日より前の稼働日だけで学習する(新しいほど重い)",
#     "内側で選んだ設定を、前の全稼働日で学び直し、次のrefit_days日に当てる。'off'なら次の窓はゲートなし(1)",
#     "閾値は固定でなく、再学習ごとに直近の成績で決め直す"
#   ],
#   "引数": {"X": "日×特徴(前日までの情報)", "pnl": "日損益", "active": "稼働日", "cfg": "設定"},
#   "戻り値": {"result": "GateResult"}
# }
def walk_forward_gate(X, pnl, active, cfg: GateConfig = GateConfig()) -> GateResult:
    pnl = np.asarray(pnl, dtype=float)
    act = np.asarray(active, dtype=bool)
    n = len(pnl)
    X = np.nan_to_num(np.asarray(X, dtype=float))
    size = np.zeros(n)
    oos = np.zeros(n, dtype=bool)
    res = GateResult(size, oos)
    cum = np.cumsum(act)
    starts = np.where(cum >= cfg.min_rows)[0]
    if len(starts) == 0:
        return res
    r = int(starts[0]) + 1
    while r < n:
        end = min(r + cfg.refit_days, n)
        rows = np.where(act[:r])[0]
        age = (r - 1) - rows
        w = decay_weights(age, cfg.halflife)
        w = w / w.mean()
        y = (pnl[rows] > 0).astype(int)
        choice, tr = _choose(X[rows], pnl[rows], y, w, cfg)
        res.trials += tr
        res.chosen.append(choice[0])
        oos[r:end] = True
        if choice[0] == "off":
            size[r:end] = 1.0
        else:
            kind, _q, thr = choice
            fit = _fit_score(kind, X[rows], y, pnl[rows], w)
            sc = fit(X[r:end])
            if cfg.soft and kind != "stump":
                # 大きさは、閾値を0.5として、学習側の得点の標準偏差で割った距離に比例(窓の将来の値は使わない)
                scale = float(fit(X[rows]).std()) + 1e-9
                size[r:end] = np.clip(0.5 + (sc - thr) / (2 * scale), 0.0, 1.0)
            else:
                size[r:end] = (sc >= thr).astype(float)
        r = end
    return res


# {
#   "責務": {"gate_stats": "ゲートの評価(学習に使わない期間だけ)。ゲートなしとの差(上積み)と、同じ開く割合のランダムなゲートとの差(技量)を出す"},
#   "引数": {"pnl": "日損益", "size": "採用の大きさ", "oos": "評価できる日", "active": "稼働日"},
#   "戻り値": {"stats": "mean_off/mean_on(全日平均bp)、uplift、skill、open_frac、日勝率(稼働日/全日)、前半・後半・直近180日の上積みと技量"}
# }
def gate_stats(pnl, size, oos, active) -> dict:
    p = np.asarray(pnl, dtype=float)[oos]
    s = np.asarray(size, dtype=float)[oos]
    a = np.asarray(active, dtype=bool)[oos]
    n = len(p)
    if n < 20:
        return {"n": n}
    g = p * s
    of = float(s[a].mean()) if a.any() else 0.0

    def sub(sl):
        pp, ss = p[sl], s[sl]
        o = float(ss.mean())
        return float((pp * ss).mean() - pp.mean()), float((pp * ss).mean() - o * pp.mean())

    h = n // 2
    out = {
        "n": n, "open_frac": of, "mean_off": float(p.mean()), "mean_on": float(g.mean()),
        "uplift": float(g.mean() - p.mean()), "skill": float(g.mean() - s.mean() * p.mean()),
        "win_off_act": _winrate(p, a), "win_on_act": _winrate(g, a & (s > 0)),
        "win_off_all": float((p > 0).mean()), "win_on_all": float((g > 0).mean()),
        "sharpe_off": float(p.mean() / (p.std() + 1e-12)), "sharpe_on": float(g.mean() / (g.std() + 1e-12)),
        "first_uplift": sub(slice(0, h))[0], "first_skill": sub(slice(0, h))[1],
        "second_uplift": sub(slice(h, n))[0], "second_skill": sub(slice(h, n))[1],
    }  # fmt: skip
    if n >= 120:
        rc = slice(max(0, n - 180), n)
        out["recent_uplift"], out["recent_skill"] = sub(rc)
    return out


# {
#   "責務": {"_winrate": "稼働日の中の勝ち日の割合"},
#   "引数": {"x": "損益", "m": "数える日"}, "戻り値": {"r": "割合(無ければnan)"}
# }
def _winrate(x, m) -> float:
    return float((x[m] > 0).mean()) if m.any() else float("nan")


# {
#   "責務": {"shift_placebo": "ゲートの日をずらした対照(評価期間の中で円周にずらす)と比べ、技量のz・片側pを出す"},
#   "処理": ["開閉の並び(開く割合・連続の癖は同じ)を、20日以上ずらした対照を多数作る", "技量 = 採用後の平均 - 開く割合×全日の平均 を各対照で出し、実際の技量を対照の分布で標準化する"],
#   "引数": {"pnl": "日損益", "size": "採用の大きさ", "oos": "評価期間", "n_shifts": "対照の数", "seed": "乱数の種"},
#   "戻り値": {"z": "標準化した技量", "p": "片側p(正規近似)", "null_sd": "対照の標準偏差"}
# }
def shift_placebo(pnl, size, oos, n_shifts: int = 300, seed: int = 0) -> dict:
    p = np.asarray(pnl, dtype=float)[oos]
    s = np.asarray(size, dtype=float)[oos]
    n = len(p)
    if n < 80 or s.std() < 1e-9:
        return {"z": 0.0, "p": 1.0, "null_sd": 0.0}
    rng = np.random.default_rng(seed)
    obs = float((p * s).mean() - s.mean() * p.mean())
    lags = rng.integers(20, max(n - 20, 21), n_shifts * 2)
    # 週の周期で元と重なる(7の倍数の)ずらしは除く
    lags = lags[lags % 7 != 0][:n_shifts]
    idx = (np.arange(n)[None, :] + lags[:, None]) % n
    sh = s[idx]
    null = (sh * p[None, :]).mean(1) - sh.mean(1) * p.mean()
    sd = float(null.std()) + 1e-12
    z = (obs - float(null.mean())) / sd
    return {"z": float(z), "p": float(1 - _ND.cdf(z)), "null_sd": sd}


# {
#   "責務": {"random_gate": "同じ開く割合の、日ごとに独立なランダムなゲートを作る(placebo)"},
#   "引数": {"size": "実際のゲート", "oos": "評価期間", "seed": "乱数の種"},
#   "戻り値": {"size": "同じ形のランダムな0/1(評価期間の外は元と同じ)"}
# }
def random_gate(size, oos, seed: int = 0) -> np.ndarray:
    s = np.asarray(size, dtype=float).copy()
    rng = np.random.default_rng(seed)
    m = np.asarray(oos, dtype=bool)
    if m.any():
        s[m] = (rng.random(m.sum()) < s[m].mean()).astype(float)
    return s


# {
#   "責務": {"shifted_gate": "ゲートの開閉の並びを、評価期間の中で円周にずらした対照を作る(placebo)"},
#   "引数": {"size": "実際のゲート", "oos": "評価期間", "lag": "ずらす日数"},
#   "戻り値": {"size": "ずらしたゲート"}
# }
def shifted_gate(size, oos, lag: int) -> np.ndarray:
    s = np.asarray(size, dtype=float).copy()
    m = np.asarray(oos, dtype=bool)
    if m.sum() > 1:
        s[m] = np.roll(s[m], lag)
    return s


# {
#   "責務": {"bh_fdr": "Benjamini-Hochbergの偽発見率の補正。通る(棄却する)かを返す"},
#   "引数": {"p": "p値の配列", "q": "偽発見率の水準"},
#   "戻り値": {"reject": "真偽の配列", "adj": "BH調整p"}
# }
def bh_fdr(p, q: float = 0.05):
    p = np.asarray(p, dtype=float)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order] * m / (np.arange(m) + 1)
    adj_sorted = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty(m)
    adj[order] = np.minimum(adj_sorted, 1.0)
    return adj <= q, adj


# {
#   "責務": {"meta_label_gate": "取引単位のゲート(メタラベリング): 各取引の特徴から『その取引は勝つ確率』を歩進で学習し、閾値以上の取引だけ採用する"},
#   "処理": ["時刻順に並べ、refit_days日ごとに再学習(それ以前の取引だけ。新しいほど重い)", "内側の歩進(前70%で学び後30%で選ぶ)でモデル・閉じる割合を選ぶ。選べなければ全部採用"],
#   "引数": {"X": "取引×特徴(取引の直前までの情報)", "pnl": "取引ごとの損益", "t_day": "取引日の番号(昇順の並びで)", "cfg": "設定", "min_rows": "最初の学習に要る取引数"},
#   "戻り値": {"take": "各取引を採用したか(学習前は False)", "oos": "評価できる取引", "trials": "試した数"}
# }
def meta_label_gate(X, pnl, t_day, cfg: GateConfig = GateConfig(), min_rows: int = 300):
    pnl = np.asarray(pnl, dtype=float)
    td = np.asarray(t_day)
    X = np.nan_to_num(np.asarray(X, dtype=float))
    n = len(pnl)
    take = np.zeros(n, dtype=bool)
    oos = np.zeros(n, dtype=bool)
    trials = 0
    if n <= min_rows:
        return take, oos, trials
    r_day = td[min_rows]
    while True:
        i0 = int(np.searchsorted(td, r_day, side="left"))
        i1 = int(np.searchsorted(td, r_day + cfg.refit_days, side="left"))
        if i0 >= n:
            break
        age = (r_day - 1) - td[:i0]
        w = decay_weights(age, cfg.halflife)
        w = w / w.mean()
        y = (pnl[:i0] > 0).astype(int)
        choice, tr = _choose(X[:i0], pnl[:i0], y, w, cfg)
        trials += tr
        oos[i0:i1] = True
        if choice[0] == "off":
            take[i0:i1] = True
        else:
            kind, _q, thr = choice
            take[i0:i1] = _fit_score(kind, X[:i0], y, pnl[:i0], w)(X[i0:i1]) >= thr
        r_day += cfg.refit_days
    return take, oos, trials


# {
#   "責務": {"pooled_walk_forward": "全流れで1つのモデルを学ぶ共有のゲート(標本が少ない流れは、他の流れの『勝つ条件』を借りる)。特徴は大きさに依らない形にしておく"},
#   "処理": [
#     "全流れ共通の再学習の日rごとに、r日より前の全流れの稼働日を積み、新しい日ほど重く、流れごとの行数で重みをそろえて学習する",
#     "内側の歩進(前70%で学び後30%の日で選ぶ): モデル(logit/gbm)×閉じる割合を、流れごとの上積みzを標準化して平均した値で選ぶ。基準を超えなければ全流れ off",
#     "閾値は、流れごとの検証の得点の分位で決める(流れごとに開く割合がそろう)"
#   ],
#   "引数": {"Xs": "流れごとの日×特徴(同じ列)", "pnls": "日×流れの損益", "acts": "日×流れの稼働", "cfg": "設定", "max_rows": "学習に使う最大の行数(多いと間引く)"},
#   "戻り値": {"results": "流れごとの GateResult(評価できない流れも含む)"}
# }
def pooled_walk_forward(Xs, pnls, acts, cfg: GateConfig = GateConfig(), max_rows: int = 40000):
    pnls = np.asarray(pnls, dtype=float)
    acts = np.asarray(acts, dtype=bool)
    n, m = pnls.shape
    Xs = [np.nan_to_num(np.asarray(x, dtype=float)) for x in Xs]
    res = [GateResult(np.zeros(n), np.zeros(n, dtype=bool)) for _ in range(m)]
    cum = np.cumsum(acts, axis=0)
    ready = (cum >= cfg.min_rows).sum(1)
    st = np.where(ready >= 5)[0]
    if len(st) == 0:
        return res
    rng = np.random.default_rng(0)
    r = int(st[0]) + 1
    while r < n:
        end = min(r + cfg.refit_days, n)
        js = [j for j in range(m) if cum[r - 1, j] >= cfg.min_rows]
        tt, jj = [], []
        for j in js:
            rows = np.where(acts[:r, j])[0]
            tt.append(rows)
            jj.append(np.full(len(rows), j))
        t_all, j_all = np.concatenate(tt), np.concatenate(jj)
        cnt = np.bincount(j_all, minlength=m)
        w = decay_weights((r - 1) - t_all, cfg.halflife) / cnt[j_all]
        w = w / w.mean()
        keep = np.arange(len(t_all))
        if len(keep) > max_rows:
            keep = np.sort(rng.choice(len(keep), max_rows, replace=False))
        t_all, j_all, w = t_all[keep], j_all[keep], w[keep]
        X = np.stack([Xs[j][t] for j, t in zip(j_all, t_all, strict=True)])
        p = pnls[t_all, j_all]
        y = (p > 0).astype(int)
        cut = np.quantile(t_all, 1 - cfg.inner_frac)
        a, b = t_all <= cut, t_all > cut
        best, bz = ("off",), -np.inf
        trials = 0
        if a.sum() > 500 and b.sum() > 200:
            for kind in [k for k in cfg.models if k != "stump"]:
                fit = _fit_score(kind, X[a], y[a], p[a], w[a])
                sb = fit(X[b])
                for q in cfg.open_qs:
                    trials += 1
                    zs, nn = 0.0, 0
                    for j in js:
                        mj = j_all[b] == j
                        if mj.sum() < 15:
                            continue
                        thr = np.quantile(sb[mj], q)
                        zs += _uplift_z(p[b][mj], sb[mj] >= thr)
                        nn += 1
                    zbar = zs / max(nn, 1) * np.sqrt(max(nn, 1))
                    if zbar >= 2.0 and zbar > bz and nn >= 5:
                        best, bz = (kind, q), zbar
        for j in js:
            res[j].trials += trials
            res[j].chosen.append(best[0])
        if best[0] == "off":
            for j in js:
                res[j].oos[r:end] = True
                res[j].size[r:end] = 1.0
        else:
            kind, q = best
            fa = _fit_score(kind, X[a], y[a], p[a], w[a])
            sb = fa(X[b])
            fit = _fit_score(kind, X, y, p, w)
            for j in js:
                mj = j_all[b] == j
                thr = np.quantile(sb[mj], q) if mj.sum() >= 15 else -np.inf
                res[j].oos[r:end] = True
                res[j].size[r:end] = (fit(Xs[j][r:end]) >= thr).astype(float)
        r = end
    return res


# {
#   "責務": {"_isotonic": "x(予測)からy(実現)への単調増加の写像を学び、新しいxに当てる関数を返す。標本が少なければ平均を返す"},
#   "引数": {"x": "予測", "y": "実現", "w": "重み"},
#   "戻り値": {"f": "xの配列→予測の配列"}
# }
def _isotonic(x, y, w=None):
    from sklearn.isotonic import IsotonicRegression

    if len(x) < 30 or np.ptp(x) < 1e-12:
        m = float(np.average(y, weights=w)) if len(y) else 0.0
        return lambda z: np.full(len(z), m)
    iso = IsotonicRegression(increasing=True, out_of_bounds="clip")
    iso.fit(x, y, sample_weight=w)
    return lambda z: iso.predict(z)


# {
#   "責務": {"pooled_expected": "全流れで1つのモデルを学び、各流れ・各日の『勝つ確率』と『期待損益』を、未来を使わず・時間減衰・定期の再学習・較正つきで予測する(場面つきの期待損益)"},
#   "処理": [
#     "目標は、損益を、その日より前の直近の標準偏差で割った値z(流れの大きさに依らない)。勝ち=損益>0",
#     "再学習の日rごとに、r日より前の全流れの稼働日を積み、新しいほど重くして、リッジ回帰(z)とロジスティック(勝ち)を学ぶ",
#     "較正: 前70%で学んだモデルの後30%への予測を、等温回帰で実現へ写し、有効日数kで全体の平均へ縮める(Platt+縮めの代わり)。最終モデルは全部で学び直し、同じ写像を当てる",
#     "予測は、r日以降の次のrefit_days日に当てる(その前の日は予測なし)"
#   ],
#   "引数": {"Xs": "流れごとの日×特徴(同じ列)", "pnls": "日×流れの損益", "acts": "日×流れの稼働", "refit_days": "再学習の間隔", "min_rows": "最初の再学習に要る日数(流れごとの稼働日の中央値)", "halflife": "学習の重みの半減期(日)", "k": "較正の縮めの有効日数", "alpha": "リッジの強さ"},
#   "戻り値": {"out": "dict: E(日×流れ。較正後の期待損益bp)、P(較正後の勝つ確率)、E_raw/P_raw(較正前)、oos(日×流れ。予測のある日)、sd(日×流れ。その日より前の標準偏差)"}
# }
def pooled_expected(
    Xs, pnls, acts, refit_days=21, min_rows=60, halflife=60.0, k=300.0, alpha=300.0
):
    from sklearn.linear_model import LogisticRegression, Ridge

    pnls = np.asarray(pnls, dtype=float)
    acts = np.asarray(acts, dtype=bool)
    n, m = pnls.shape
    Xs = [np.nan_to_num(np.asarray(x, dtype=float)) for x in Xs]
    sd = np.zeros((n, m))
    for j in range(m):
        p = np.where(acts[:, j], pnls[:, j], 0.0)
        c1 = np.concatenate([[0.0], np.cumsum(p)])
        c2 = np.concatenate([[0.0], np.cumsum(p * p)])
        ca = np.concatenate([[0.0], np.cumsum(acts[:, j].astype(float))])
        t = np.arange(n)
        lo = np.maximum(t - 60, 0)
        na = np.maximum(ca[t] - ca[lo], 1.0)
        mu = (c1[t] - c1[lo]) / na
        sd[:, j] = np.sqrt(np.maximum((c2[t] - c2[lo]) / na - mu * mu, 0.0))
    sd = np.maximum(sd, 1e-6)
    out = {k_: np.full((n, m), np.nan) for k_ in ("E", "P", "E_raw", "P_raw")}
    oos = np.zeros((n, m), dtype=bool)
    zraw = np.zeros((n, m))
    lraw = np.zeros((n, m))
    cum = np.cumsum(acts, axis=0)
    ready = (cum >= min_rows).sum(1)
    st = np.where(ready >= 5)[0]
    if len(st) == 0:
        out.update(oos=oos, sd=sd)
        return out
    r = int(st[0]) + 1
    while r < n:
        end = min(r + refit_days, n)
        js = [j for j in range(m) if cum[r - 1, j] >= min_rows]
        t_all = np.concatenate([np.where(acts[:r, j] & (sd[:r, j] > 1e-5))[0] for j in js])
        j_all = np.concatenate(
            [np.full(int((acts[:r, j] & (sd[:r, j] > 1e-5)).sum()), j) for j in js]
        )
        X = np.stack([Xs[j][t] for j, t in zip(j_all, t_all, strict=True)])
        z = np.clip(pnls[t_all, j_all] / sd[t_all, j_all], -5, 5)
        y = (pnls[t_all, j_all] > 0).astype(int)
        w = decay_weights((r - 1) - t_all, halflife)
        w = w / w.mean()
        cut = np.quantile(t_all, 0.7)
        a, b = t_all <= cut, t_all > cut

        # 繰り返しの中の値は、定義の時点のものを引数の既定値で固定します
        def fit(msk, w=w, X=X, z=z, y=y):
            mu = (w[msk, None] * X[msk]).sum(0) / w[msk].sum()
            s = np.sqrt((w[msk, None] * (X[msk] - mu) ** 2).sum(0) / w[msk].sum()) + 1e-9
            rg = Ridge(alpha=alpha).fit((X[msk] - mu) / s, z[msk], sample_weight=w[msk])
            lg = (
                LogisticRegression(C=0.05, max_iter=200).fit(
                    (X[msk] - mu) / s, y[msk], sample_weight=w[msk]
                )
                if y[msk].min() != y[msk].max()
                else None
            )
            return lambda Z: (
                rg.predict((Z - mu) / s),
                lg.decision_function((Z - mu) / s) if lg is not None else np.zeros(len(Z)),
            )

        zb, lb = fit(a)(X[b])
        # 較正の標本: 過去の再学習の窓での、本番と同じ手順の予測(未来を使わない)と実現。少なければ内側の後30%の予測も足す
        hm = np.zeros((n, m), dtype=bool)
        hm[:r] = oos[:r] & acts[:r] & (sd[:r] > 1e-5)
        ht, hj = np.where(hm)
        cz = [zraw[ht, hj]]
        cr = [np.clip(pnls[ht, hj] / sd[ht, hj], -5, 5)]
        cl = [lraw[ht, hj]]
        cy = [(pnls[ht, hj] > 0).astype(float)]
        cw = [decay_weights((r - 1) - ht, halflife)]
        if len(ht) < 800:
            cz.append(zb)
            cr.append(z[b])
            cl.append(lb)
            cy.append(y[b].astype(float))
            cw.append(w[b])
        cz, cr, cl, cy, cw = (np.concatenate(v) for v in (cz, cr, cl, cy, cw))
        nb = len(cz)
        lam = nb / (nb + k)
        z0 = float(np.average(cr, weights=cw))
        y0 = float(np.average(cy, weights=cw))
        mz = float(np.average(cz, weights=cw))
        vz = float(np.average((cz - mz) ** 2, weights=cw)) + 1e-12
        beta = float(np.clip(np.average((cz - mz) * (cr - z0), weights=cw) / vz, 0.0, 1.0))
        if cy.min() != cy.max() and nb >= 100:
            cal = LogisticRegression(C=1.0, max_iter=200).fit(cl[:, None], cy, sample_weight=cw)
            slope = max(float(cal.coef_[0, 0]), 0.0)
            c0 = float(cal.intercept_[0])
        else:
            slope, c0 = 0.0, float(np.log(max(y0, 1e-3) / max(1 - y0, 1e-3)))
        full = fit(np.ones(len(z), dtype=bool))
        rows = [(j, t) for j in js for t in range(r, end)]
        jj = np.array([x[0] for x in rows])
        tt = np.array([x[1] for x in rows])
        zn, ln = full(np.stack([Xs[j][t] for j, t in rows]))
        pn = 1 / (1 + np.exp(-ln))
        ze = z0 + lam * beta * (zn - mz)
        pe = 1 / (1 + np.exp(-(c0 + lam * slope * ln)))
        zraw[tt, jj] = zn
        lraw[tt, jj] = ln
        out["E_raw"][tt, jj] = zn * sd[tt, jj]
        out["P_raw"][tt, jj] = pn
        out["E"][tt, jj] = ze * sd[tt, jj]
        out["P"][tt, jj] = pe
        oos[tt, jj] = True
        r = end
    out.update(oos=oos, sd=sd)
    return out


# {
#   "責務": {"calibration_table": "予測(勝つ確率か期待損益)の十分位ごとに、予測の平均と実現の平均を並べ、傾き・ECE・順位相関を出す(『自信=結果』の確認)"},
#   "引数": {"pred": "予測", "real": "実現(勝ちは0/1、期待損益はbp)", "bins": "分位の数"},
#   "戻り値": {"table": "[(十分位, 件数, 予測の平均, 実現の平均)]", "slope": "実現を予測へ回帰した傾き(1が理想)", "ece": "件数で重みづけた|予測-実現|の平均", "rho": "順位相関"}
# }
def calibration_table(pred, real, bins: int = 10) -> dict:
    p = np.asarray(pred, dtype=float)
    y = np.asarray(real, dtype=float)
    ok = np.isfinite(p) & np.isfinite(y)
    p, y = p[ok], y[ok]
    if len(p) < bins * 5:
        return {"table": [], "slope": None, "ece": None, "rho": None}
    order = np.argsort(p, kind="stable")
    parts = np.array_split(order, bins)
    table = [
        (i + 1, len(ix), float(p[ix].mean()), float(y[ix].mean())) for i, ix in enumerate(parts)
    ]
    ece = float(sum(n * abs(a - b) for _, n, a, b in table) / len(p))
    vp = p.var()
    slope = float(np.cov(p, y)[0, 1] / vp) if vp > 1e-12 else None
    rp = np.argsort(np.argsort(p)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    rho = float(np.corrcoef(rp, ry)[0, 1])
    return {"table": table, "slope": slope, "ece": ece, "rho": rho}
