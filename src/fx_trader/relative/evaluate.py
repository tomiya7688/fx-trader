# ruff: noqa: E501
# {
#   "責務": {"evaluate": "相対値の特徴を使った予測と流れの評価。四半期ごとの歩進(未来を使わない再学習)、正解率・自信別の正解率・較正・費用後の期待値・日の勝率とシャープ・前半後半・直近の窓・補正後の有意性"},
#   "補足": [
#     "モデルは時間減衰の重みつきのL2ロジスティック。重みの半減期は呼び出し側が渡す",
#     "自信の閾値は、直前までの歩進の予測(過去の四半期)の分位だけで決める",
#     "日の境界は日本時間7:00(integration.streams.trading_day)"
#   ]
# }
import math

import numpy as np

from fx_trader.integration.metrics import daily_metrics, extended_metrics
from fx_trader.integration.streams import trading_day
from fx_trader.relative.weights import decay_weights

QUARTER_MS = 91 * 86_400_000


# {
#   "責務": {"quarter_ids": "UTCミリ秒を、暦の四半期の通し番号にする"},
#   "引数": {"ts_ms": "UTCミリ秒の配列"},
#   "戻り値": {"q": "年*4+四半期(0〜3)"}
# }
def quarter_ids(ts_ms) -> np.ndarray:
    d = np.asarray(ts_ms, dtype="int64").astype("datetime64[ms]")
    y = d.astype("datetime64[Y]").astype(int) + 1970
    m = d.astype("datetime64[M]").astype(int) % 12
    return y * 4 + m // 3


# {
#   "責務": {"_newton_logit": "重みつきL2ロジスティック回帰をニュートン法で解く(切片は罰しない。sklearnのC=1/lamと同じ目的関数)"},
#   "引数": {"x": "(n,F)標準化済み", "y": "(n,)0/1", "w": "(n,)標本の重み", "lam": "L2の強さ", "iters": "反復の上限", "beta0": "初期値(前の四半期の解)"},
#   "戻り値": {"beta": "(F+1,)先頭が切片"}
# }
def _newton_logit(x, y, w, lam, iters=12, beta0=None):
    n, f = x.shape
    xa = np.hstack([np.ones((n, 1)), x]).astype(np.float64)
    beta = np.zeros(f + 1) if beta0 is None else beta0.copy()
    pen = np.full(f + 1, lam)
    pen[0] = 0.0
    for _ in range(iters):
        z = xa @ beta
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        g = xa.T @ (w * (p - y)) + pen * beta
        h = (xa * (w * p * (1 - p) + 1e-9)[:, None]).T @ xa + np.diag(pen + 1e-6)
        step = np.linalg.solve(h, g)
        beta -= step
        if np.abs(step).max() < 2e-3:
            break
    return beta


# {
#   "責務": {"walk_forward_logit": "四半期ごとに再学習し、次の四半期を予測する歩進(未来を使わない)。学習は、四半期の開始より前で、ラベルの先読み期間(embargo)を除いた行だけ"},
#   "引数": {"x": "(N,F)特徴", "y": "(N,)0/1", "ts_ms": "(N,)決定時刻(昇順)", "horizon_ms": "ラベルの先読み期間", "half_life_days": "重みの半減期(日)。Noneで均等", "c": "L2の強さの逆数", "min_train": "学習の最小行数", "first_ts_ms": "予測を始める時刻(これより前の四半期は予測しない)", "train_stride": "学習の行を間引く間隔(重なるラベルの冗長を減らして速くする)"},
#   "戻り値": {"p": "(N,)歩進の上昇確率。予測できない行はnan"}
# }
def walk_forward_logit(
    x,
    y,
    ts_ms,
    horizon_ms,
    half_life_days=None,
    c=0.05,
    min_train=2000,
    first_ts_ms=None,
    train_stride=1,
):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y)
    ts_ms = np.asarray(ts_ms, dtype=np.int64)
    qs = quarter_ids(ts_ms)
    p = np.full(len(y), np.nan)
    beta = None
    ok_all = ~np.isnan(x).any(axis=1) & ~np.isnan(y.astype(float))
    for q in np.unique(qs):
        te = np.where((qs == q) & ok_all)[0]
        if len(te) == 0:
            continue
        t0 = ts_ms[np.where(qs == q)[0][0]]
        if first_ts_ms is not None and t0 < first_ts_ms:
            continue
        tr = np.where((ts_ms <= t0 - horizon_ms) & ok_all)[0][::train_stride]
        if len(tr) < min_train or len(np.unique(y[tr])) < 2:
            continue
        mu, sd = x[tr].mean(0), x[tr].std(0) + 1e-12
        age = (t0 - ts_ms[tr]) / 86_400_000.0
        w = decay_weights(age, half_life_days)
        beta = _newton_logit(
            np.clip((x[tr] - mu) / sd, -6, 6), y[tr].astype(float), w, 1.0 / c, beta0=beta
        )
        z = np.clip((x[te] - mu) / sd, -6, 6) @ beta[1:] + beta[0]
        p[te] = 1.0 / (1.0 + np.exp(-z))
    return p


# {
#   "責務": {"calibration": "予測確率の較正を測る(Brier、ECE(10分割)、傾き)"},
#   "引数": {"p": "確率", "y": "0/1"},
#   "戻り値": {"stats": "brier, ece, slope(1に近いほど良い。logit(p)を説明変数にした回帰の傾き), base_brier(定数予測のBrier)"}
# }
def calibration(p, y) -> dict:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, dtype=float)
    brier = float(np.mean((p - y) ** 2))
    bins = np.minimum((p * 10).astype(int), 9)
    ece = 0.0
    for b in range(10):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    z = np.log(p / (1 - p))
    zc = z - z.mean()
    slope = (
        float((zc * (y - y.mean())).sum() / (zc * zc).sum() * 4.0)
        if (zc * zc).sum() > 0
        else float("nan")
    )
    return {
        "brier": brier,
        "ece": float(ece),
        "slope": slope,
        "base_brier": float(y.mean() * (1 - y.mean())),
    }


# {
#   "責務": {"causal_threshold": "自信(|p-0.5|)の閾値を、直前までの四半期の歩進の予測だけから決める(上位coverageの割合を通す値)"},
#   "引数": {"conf": "(N,)自信(nan可)", "qid": "(N,)四半期番号", "coverage": "通す割合(0〜1)", "min_hist": "履歴の最小件数"},
#   "戻り値": {"thr": "(N,)閾値(履歴が足りない行はinf)"}
# }
def causal_threshold(conf, qid, coverage: float, min_hist: int = 500) -> np.ndarray:
    conf = np.asarray(conf, dtype=float)
    thr = np.full(len(conf), np.inf)
    for q in np.unique(qid):
        past = conf[(qid < q) & ~np.isnan(conf)]
        if len(past) >= min_hist:
            thr[qid == q] = np.quantile(past, 1.0 - coverage)
    return thr


# {
#   "責務": {"trade_pnl": "予測から取引の損益(bp)を作る: 上昇確率が0.5超なら買い、未満なら売り。スプレッド(往復1回ぶん)を引く"},
#   "引数": {"p": "確率", "fwd_bp": "先のh後の収益(bp)", "cost_bp": "1取引の費用(bp)(スカラーか配列)", "mask": "取引する行(bool)"},
#   "戻り値": {"pnl": "(N,)損益。取引しない行は0", "side": "(N,)+1/-1/0"}
# }
def trade_pnl(p, fwd_bp, cost_bp, mask) -> tuple[np.ndarray, np.ndarray]:
    side = np.where(mask, np.sign(np.asarray(p) - 0.5), 0.0)
    pnl = side * np.asarray(fwd_bp) - np.where(side != 0, cost_bp, 0.0)
    return np.nan_to_num(pnl), side


# {
#   "責務": {"to_daily": "決定ごとの損益を、取引日(日本時間7:00境)ごとに足す。h時間先の決定が毎時あるので、損益をhで割って1単位のポジションに換算する"},
#   "引数": {"ts_ms": "決定時刻", "pnl": "決定ごとの損益(bp)", "side": "売買の向き(0は取引なし)", "hours": "保有の時間(h)"},
#   "戻り値": {"days": "取引日の番号", "pnl": "日損益(bp)", "active": "取引があった日"}
# }
def to_daily(ts_ms, pnl, side, hours: float):
    day = trading_day(ts_ms)
    ud, inv = np.unique(day, return_inverse=True)
    d = np.bincount(inv, np.asarray(pnl, dtype=float) / hours, minlength=len(ud))
    act = np.bincount(inv, (np.asarray(side) != 0).astype(float), minlength=len(ud)) > 0
    return ud, d, act


# {
#   "責務": {"mean_t_stat": "日損益の平均のt値(日の自己相関に強いブロック法の標準誤差)と、正規近似の片側p値"},
#   "引数": {"x": "日損益", "block": "ブロック長"},
#   "戻り値": {"t": "t値", "p": "片側p値(平均が0以下という帰無仮説)"}
# }
def mean_t_stat(x, block: int = 5) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 2 * block:
        return float("nan"), float("nan")
    xc = x - x.mean()
    nb = n // block
    sums = xc[: nb * block].reshape(nb, block).sum(1)
    se = math.sqrt((sums**2).sum()) / (nb * block)  # ブロック和の二乗和 / n'^2 の平方根
    t = x.mean() / se if se > 0 else float("nan")
    return float(t), float(0.5 * math.erfc(t / math.sqrt(2))) if not math.isnan(t) else float("nan")


# {
#   "責務": {"stream_report": "日損益の流れを、全期間・前半・後半・直近(90/180/365日)で並べた指標にする。1つの指標にしない"},
#   "引数": {"days": "取引日の番号", "pnl": "日損益", "active": "取引日", "n_trials": "試した数(Bonferroni用)"},
#   "戻り値": {"report": "辞書: all/first/second/recent, ext(追加の指標), t, p, p_bonf"}
# }
def stream_report(days, pnl, active, n_trials: int = 1) -> dict:
    pnl = np.asarray(pnl, dtype=float)
    act = np.asarray(active, dtype=bool)
    xs = pnl[act]
    half = len(pnl) // 2
    out = {
        "all": daily_metrics(pnl, act),
        "first": daily_metrics(pnl[:half], act[:half]),
        "second": daily_metrics(pnl[half:], act[half:]),
    }
    for w in (90, 180, 365):
        out[f"r{w}"] = daily_metrics(pnl[-w:], act[-w:]) if len(pnl) > w else None
    out["ext"] = extended_metrics(xs)
    t, p = mean_t_stat(xs)
    out["t"], out["p"], out["p_bonf"] = (
        t,
        p,
        (min(1.0, p * n_trials) if not math.isnan(p) else float("nan")),
    )
    return out


# {
#   "責務": {"prediction_report": "歩進の予測を、正解率・自信別の正解率・較正・費用後の期待値・日の指標で評価する"},
#   "引数": {"p": "歩進の確率(nanは対象外)", "fwd_bp": "先の収益(bp)", "ts_ms": "決定時刻", "cost_bp": "1取引の費用(bp)", "hours": "保有の時間(h)", "coverages": "自信別の割合", "n_trials": "試した数"},
#   "戻り値": {"report": "辞書: n, acc, cal, cov(割合ごとの正解率・費用後の1取引の期待値・日の指標)"}
# }
def prediction_report(
    p, fwd_bp, ts_ms, cost_bp, hours, coverages=(1.0, 0.5, 0.2, 0.1, 0.05, 0.02), n_trials=1
) -> dict:
    p = np.asarray(p, dtype=float)
    fwd = np.asarray(fwd_bp, dtype=float)
    ts_ms = np.asarray(ts_ms)
    ok = ~np.isnan(p) & ~np.isnan(fwd) & (fwd != 0)  # 変化の無い行は方向が無いので除く
    y = (fwd > 0).astype(float)
    qid = quarter_ids(ts_ms)
    conf = np.abs(p - 0.5)
    rep = {"n": int(ok.sum())}
    if ok.sum() == 0:
        return rep
    rep["acc"] = float(((p[ok] > 0.5) == (y[ok] > 0)).mean())
    rep["cal"] = calibration(p[ok], y[ok])
    rep["cov"] = {}
    for cv in coverages:
        thr = (
            causal_threshold(np.where(ok, conf, np.nan), qid, cv)
            if cv < 1
            else np.full(len(p), -1.0)
        )
        m = ok & (conf >= thr) & (thr < np.inf)
        if m.sum() < 30:
            continue
        pnl, side = trade_pnl(p, fwd, cost_bp, m)
        gross = side * fwd
        days, d, act = to_daily(ts_ms[m], pnl[m], side[m], hours)
        # 取引の無い日も0で入れて、全期間の日にそろえる
        alldays, inv = np.unique(trading_day(ts_ms[ok]), return_inverse=True)
        full = np.zeros(len(alldays))
        fa = np.zeros(len(alldays), dtype=bool)
        idx = np.searchsorted(alldays, days)
        full[idx], fa[idx] = d, act
        rep["cov"][cv] = {
            "n": int(m.sum()),
            "acc": float(((p[m] > 0.5) == (y[m] > 0)).mean()),
            "gross_bp": float(gross[m].mean()),
            "net_bp": float(pnl[m].mean()),
            "stream": stream_report(alldays, full, fa, n_trials),
            "days": alldays,
            "daily": full,
            "active": fa,
        }
    return rep


# {
#   "責務": {"select_sequential": "半減期の候補ごとの歩進の予測から、直前の四半期の対数損失が最小の候補を、四半期ごとに選んで1本の予測にする(未来を使わない)"},
#   "引数": {"ps": "候補名→(N,)歩進の確率", "y": "(N,)0/1", "ts_ms": "決定時刻", "default": "最初の四半期に使う候補名"},
#   "戻り値": {"p": "(N,)選んだ予測", "chosen": "四半期番号→選んだ候補名"}
# }
def select_sequential(ps, y, ts_ms, default):
    y = np.asarray(y, dtype=float)
    qid = quarter_ids(ts_ms)
    qs = np.unique(qid)
    names = list(ps)
    p = np.full(len(y), np.nan)
    chosen = {}
    last_loss = None
    for q in qs:
        m = qid == q
        pick = default
        if last_loss is not None:
            avail = {k: v for k, v in last_loss.items() if not math.isnan(v)}
            if avail:
                pick = min(avail, key=avail.get)
        chosen[int(q)] = pick
        p[m] = ps[pick][m]
        ok = m & ~np.isnan(y)
        for k in names:
            ok &= ~np.isnan(ps[k])  # 全候補が予測を持つ行だけで損失を比べる
        last_loss = {}
        for k in names:
            pk = np.clip(ps[k][ok], 1e-6, 1 - 1e-6)
            last_loss[k] = (
                float(-np.mean(y[ok] * np.log(pk) + (1 - y[ok]) * np.log(1 - pk)))
                if ok.sum() > 50
                else float("nan")
            )
    return p, chosen


# {
#   "責務": {"merge_daily": "複数の対象の日損益を、日付をそろえて平均する(等配分の合成の流れ)"},
#   "引数": {"items": "(days, daily, active)の列"},
#   "戻り値": {"days": "日", "daily": "平均の日損益", "active": "どれかが取引した日"}
# }
def merge_daily(items):
    alld = np.unique(np.concatenate([i[0] for i in items]))
    s = np.zeros(len(alld))
    a = np.zeros(len(alld), dtype=bool)
    for days, d, act in items:
        idx = np.searchsorted(alld, days)
        s[idx] += d
        a[idx] |= act
    return alld, s / len(items), a
