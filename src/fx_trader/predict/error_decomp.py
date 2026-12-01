# {
#   "責務": {
#     "error_decomp": "60分予測の当たり外れを、銘柄・時間帯・曜日・荒さ・自信・特徴・誤りの重なりで分解する部品"
#   },
#   "補足": [
#     "入力は保存済みの歩進予測(行ごとの予測スコア・1本遅れの先のリターン・時刻・銘柄)。学習はしない",
#     "日の境界は日本時間7:00(UTC+2時間で日に割る。integration/streams.pyと同じ)",
#     "標準誤差は日ごとの塊で出す(同じ日の行は相関するため、行数で割ると過大評価になる)"
#   ]
# }
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from fx_trader.predict.selection import trailing_share_mask

_BAR_MS = 300_000
_DAY_SHIFT_MS = 2 * 3_600_000
_DAY_MS = 86_400_000
_JST_MS = 9 * 3_600_000


# {
#   "責務": {"trade_frame": "予測スコアから、自信が直前の上位shareの行を1本遅れの取引にして、行ごとの結果の表を作る"},
#   "処理": [
#     "スコアの符号を向き、絶対値を自信とする",
#     "閾値は直前30日の分布だけから決める(未来を使わない)",
#     "総損益=向き×先のリターン(bp)、費用後=総損益-費用",
#     "日本時間の時刻・曜日・日番号を付ける"
#   ],
#   "引数": {
#     "score": "予測スコア(符号が向き。確率型は上がる確率-0.5)",
#     "conf": "取引の選別に使う自信(Noneはスコアの絶対値)。期待値順位や変動の重みを入れた自信を渡せる",
#     "y": "1本遅れの先の対数リターン",
#     "t": "予測時刻(ms)",
#     "sym": "銘柄",
#     "share": "取引する上位の割合",
#     "cost_bp": "往復の費用(bp)",
#     "h": "先の幅(5分の本数)。決済時刻の計算に使う"
#   },
#   "戻り値": {"df": "列 sym,t,day,hour,dow,conf,dir,gross,net,win を持つ取引の表。スコアが無い行・取引でない行は含めない"}
# }
def trade_frame(
    score: np.ndarray,
    y: np.ndarray,
    t: np.ndarray,
    sym: np.ndarray,
    share: float,
    cost_bp: float,
    h: int,
    conf: np.ndarray | None = None,
) -> pd.DataFrame:
    score = np.asarray(score, dtype=np.float64)
    cf = np.abs(score) if conf is None else np.asarray(conf, dtype=np.float64)
    ok = np.isfinite(score) & np.isfinite(cf)
    idx = np.where(ok)[0]
    idx = idx[np.argsort(t[idx], kind="stable")]
    mask = np.zeros(len(score), dtype=bool)
    mask[idx] = trailing_share_mask(cf[idx], t[idx], share)
    sel = np.where(mask)[0]
    gross = np.sign(score[sel]) * y[sel] * 1e4
    # 入りは予測の次の足、出るのはh本後。日はその入りの時刻で決める
    entry = t[sel] + _BAR_MS
    jst = entry + _JST_MS
    return pd.DataFrame(
        {
            "sym": np.asarray(sym)[sel],
            "t": t[sel],
            "day": (t[sel] + _BAR_MS * (h + 1) + _DAY_SHIFT_MS) // _DAY_MS,
            "hour": (jst // 3_600_000) % 24,
            "dow": ((jst // _DAY_MS) + 3) % 7,
            "conf": cf[sel],
            "dir": np.sign(score[sel]),
            "gross": gross,
            "net": gross - cost_bp,
            "win": (gross > 0).astype(int),
        }
    )


# {
#   "責務": {"slice_table": "取引の表を1つの切り口で分け、各区分の件数・正解率・総損益・費用後・日ごとの塊のt値・日の勝率を出す"},
#   "処理": ["区分ごとに、日で合算した費用後の損益から、標準誤差とt値と日の勝率を出す"],
#   "引数": {"df": "trade_frameの出力", "key": "切り口の列名、または区分を表す配列"},
#   "戻り値": {"out": "区分を行にした表(n,days,acc,gross,net,t,daywin)"}
# }
def slice_table(df: pd.DataFrame, key) -> pd.DataFrame:
    k = df[key] if isinstance(key, str) else pd.Series(np.asarray(key), index=df.index)
    rows = []
    for name, g in df.groupby(k, observed=True):
        d = g.groupby("day")["net"].sum()
        m = d.mean()
        se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 2 else np.nan
        rows.append(
            {
                "区分": name,
                "n": len(g),
                "days": len(d),
                "acc": g["win"].mean(),
                "gross": g["gross"].mean(),
                "net": g["net"].mean(),
                "t": m / se if se and se > 0 else np.nan,
                "daywin": float((d > 0).mean()),
            }
        )
    return pd.DataFrame(rows).set_index("区分")


# {
#   "責務": {"vol_bucket": "1本の変動を、銘柄ごとの三分位(低・中・高)の区分にする"},
#   "引数": {"vol": "行ごとの1本の変動", "sym": "銘柄"},
#   "戻り値": {"b": "文字列の配列('1低','2中','3高')"},
#   "補足": ["分析用。三分位は全期間の分布で決めるので、運用の判定には使わない(運用は直前の分布だけを使う)"]
# }
def vol_bucket(vol: np.ndarray, sym: np.ndarray) -> np.ndarray:
    out = np.empty(len(vol), dtype=object)
    for s in np.unique(sym):
        m = sym == s
        q1, q2 = np.nanquantile(vol[m], [1 / 3, 2 / 3])
        out[m] = np.where(vol[m] <= q1, "1低", np.where(vol[m] <= q2, "2中", "3高"))
    return out


# {
#   "責務": {"calibration_deciles": "予測確率を十分位に分け、予測した上がる確率と実際に上がった率を並べる(自信と結果が合っているかの表)"},
#   "処理": ["確率=スコア+0.5を、全行の分位で10に分け、区分ごとの予測平均・実現率・件数を出す", "予測と実現の傾き(区分間の回帰の傾き)と、予測が大きい側3区分の絶対誤差の平均も返す"],
#   "引数": {"score": "上がる確率-0.5", "y": "先のリターン"},
#   "戻り値": {"table": "十分位の表(pred,real,n)", "slope": "実現率を予測に回帰した傾き(1が理想)", "ece": "件数加重の絶対誤差"}
# }
def calibration_deciles(score: np.ndarray, y: np.ndarray):
    ok = np.isfinite(score)
    p = np.clip(score[ok] + 0.5, 1e-4, 1 - 1e-4)
    yb = (y[ok] > 0).astype(float)
    dec = np.minimum((pd.Series(p).rank(pct=True, method="first").values * 10).astype(int), 9)
    t = (
        pd.DataFrame({"pred": p, "real": yb, "d": dec})
        .groupby("d")
        .agg(pred=("pred", "mean"), real=("real", "mean"), n=("real", "size"))
    )
    slope = float(np.polyfit(t["pred"] - 0.5, t["real"] - 0.5, 1)[0]) if len(t) > 2 else np.nan
    ece = float((np.abs(t["pred"] - t["real"]) * t["n"]).sum() / t["n"].sum())
    return t, slope, ece


# {
#   "責務": {"confidence_decile_table": "自信(絶対値)の十分位ごとに、正解率と総損益と費用後を出し、自信が高いほど当たるか(単調か)を見る"},
#   "引数": {"score": "スコア", "y": "先のリターン", "cost_bp": "往復の費用"},
#   "戻り値": {"table": "自信の十分位(0が最低,9が最高)の表(acc,gross,net,n)", "rho": "十分位番号と正解率の順位相関"}
# }
def confidence_decile_table(score: np.ndarray, y: np.ndarray, cost_bp: float):
    ok = np.isfinite(score)
    s, yy = score[ok], y[ok]
    conf = np.abs(s)
    dec = np.minimum((pd.Series(conf).rank(pct=True, method="first").values * 10).astype(int), 9)
    g = np.sign(s) * yy * 1e4
    t = (
        pd.DataFrame({"d": dec, "gross": g, "win": (g > 0).astype(float)})
        .groupby("d")
        .agg(acc=("win", "mean"), gross=("gross", "mean"), n=("win", "size"))
    )
    t["net"] = t["gross"] - cost_bp
    rho = float(spearmanr(t.index, t["acc"])[0])
    return t, rho


# {
#   "責務": {"feature_contrib": "特徴ごとに、四半期ごとの順位相関(特徴と先のリターン)の平均・符号の一致率・t値と、ロジスティック係数の平均を出す"},
#   "処理": ["四半期ごとに、特徴を銘柄内で順位にして(銘柄の水準差を除く)、先のリターンとのスピアマン相関を出す", "平均/標準誤差=t値、符号が全体の平均と同じ四半期の割合=一致率", "標準化した特徴でロジスティック回帰(強い縮め)を四半期ごとに当てはめ、係数の平均を出す"],
#   "引数": {"x": "特徴行列", "y": "先のリターン", "t": "時刻ms", "sym": "銘柄", "names": "列名"},
#   "戻り値": {"table": "特徴を行にした表(ic,t,agree,coef)。|t|の降順"}
# }
def feature_contrib(
    x: np.ndarray, y: np.ndarray, t: np.ndarray, sym: np.ndarray, names
) -> pd.DataFrame:
    from sklearn.linear_model import LogisticRegression

    q = t // (_DAY_MS * 91)
    ics = {n: [] for n in names}
    coefs = []
    for fq in np.unique(q):
        m = q == fq
        if m.sum() < 500:
            continue
        xm, ym = x[m], y[m]
        # 銘柄内の順位にする(銘柄ごとの水準差を除く)
        rk = np.empty_like(xm)
        for s in np.unique(sym[m]):
            ms = sym[m] == s
            rk[ms] = pd.DataFrame(xm[ms]).rank(pct=True).values
        for j, n in enumerate(names):
            ics[n].append(spearmanr(rk[:, j], ym)[0])
        sd = xm.std(0) + 1e-9
        z = np.clip((xm - xm.mean(0)) / sd, -6, 6)
        coefs.append(LogisticRegression(C=0.05, max_iter=200).fit(z, (ym > 0).astype(int)).coef_[0])
    rows = []
    cm = np.mean(coefs, axis=0) if coefs else np.zeros(len(names))
    for j, n in enumerate(names):
        a = np.array([v for v in ics[n] if np.isfinite(v)])
        if len(a) < 3:
            continue
        m = a.mean()
        rows.append(
            {
                "特徴": n,
                "ic": m,
                "t": m / (a.std(ddof=1) / np.sqrt(len(a)) + 1e-12),
                "agree": float((np.sign(a) == np.sign(m)).mean()),
                "coef": cm[j],
                "q": len(a),
            }
        )
    out = pd.DataFrame(rows).set_index("特徴")
    return out.reindex(out["t"].abs().sort_values(ascending=False).index)


# {
#   "責務": {"error_overlap": "複数の手法が同じ行で外すか(誤りの重なり)を測る"},
#   "処理": ["全手法のスコアが有限な行だけを使う", "行ごとの正誤(符号一致)の相関行列を出す", "全手法が外す行の割合と、独立を仮定した割合(各誤り率の積)を並べる"],
#   "引数": {"scores": "手法名→スコアの配列(同じ行順)", "y": "先のリターン"},
#   "戻り値": {"corr": "正誤の相関行列(DataFrame)", "all_wrong": "全手法が外す割合", "indep": "独立なら期待される割合", "n": "使った行数"}
# }
def error_overlap(scores: dict, y: np.ndarray):
    names = list(scores)
    ok = np.ones(len(y), dtype=bool)
    for v in scores.values():
        ok &= np.isfinite(v) & (v != 0)
    yb = np.sign(y[ok])
    right = pd.DataFrame({k: (np.sign(scores[k][ok]) == yb).astype(float) for k in names})
    wrong = 1 - right
    return (
        right.corr(),
        float(wrong.prod(axis=1).mean()),
        float(np.prod(wrong.mean().values)),
        int(ok.sum()),
    )


# {
#   "責務": {"window_stats": "日の損益の列から、全期間と直近90・180・365日の、日勝率・Wilson下限・日シャープ・平均を出す"},
#   "引数": {"daily": "index=日番号の日の損益(取引の無い日は含めない)"},
#   "戻り値": {"rows": "窓名→指標の辞書(days,win,wilson,sharpe,mean,skew,median)"},
#   "補足": ["日勝率が高いのに日シャープが0に近い時は、損益の分布が負に歪んでいる(小さく勝ち、たまに大きく負ける)。skew・medianで見分ける"]
# }
def window_stats(daily: pd.Series) -> dict:
    daily = daily.sort_index()
    out = {}
    last = daily.index.max() if len(daily) else 0
    for name, w in (("全期間", None), ("365", 365), ("180", 180), ("90", 90)):
        d = daily if w is None else daily[daily.index > last - w]
        n = len(d)
        if n < 5:
            out[name] = dict(
                days=n,
                win=np.nan,
                wilson=np.nan,
                sharpe=np.nan,
                mean=np.nan,
                skew=np.nan,
                median=np.nan,
            )
            continue
        k = int((d > 0).sum())
        p = k / n
        z = 1.96
        den = 1 + z * z / n
        lo = (p + z * z / (2 * n) - z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / den
        out[name] = dict(
            days=n,
            win=p,
            wilson=float(lo),
            sharpe=float(d.mean() / (d.std() + 1e-9)),
            mean=float(d.mean()),
            skew=float(d.skew()),
            median=float(d.median()),
        )
    return out
