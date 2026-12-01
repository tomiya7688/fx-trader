# ruff: noqa: E501
# {
#   "責務": {
#     "relationship_scan": "『ある資産の動きが、別の資産の動きに先行・乖離・時間帯の差として現れるか』を、同じ手順で測る部品。信号→日損益(費用後)→複数の指標・前半後半・直近窓・補正後の有意性・流れ(Stream)化まで"
#   },
#   "補足": [
#     "損益の単位はbp(1単位を建てた時の費用後)。1日1回の取引を基本にし、日の番号は integration.streams.trading_day と同じ(日本時間7:00境)",
#     "向きは2通り: 『仮説の向き(事前に決めた固定)』と『未来を使わない逐次の向き(その日より前の信号×結果の累積の符号)』。全期間で向きを選んだ成績だけを並べない",
#     "有意性はt検定(正規近似)と、信号の循環シフト検定の両方を出し、試した数kでBonferroni補正した値も出す",
#     "指標は1つにしない(日勝率とその下限、日シャープ、平均bp、最悪の日、最大DD、前半・後半、直近90・180・365日)"
#   ]
# }
from dataclasses import dataclass
from math import erf, sqrt

import numpy as np

from fx_trader.integration.metrics import daily_metrics, wilson
from fx_trader.integration.streams import Stream


# {
#   "責務": {"asof_values": "時刻の列ごとに、その時刻以前(遅れlag_ms引き)で最後に確定した値を引く(未来を見ない結合)"},
#   "引数": {"src_ts": "値の確定時刻(昇順)", "src_val": "値", "query_ts": "引きたい時刻", "lag_ms": "追加の遅れ(既定0)"},
#   "戻り値": {"vals": "query_tsごとの値。該当が無ければNaN"}
# }
def asof_values(src_ts, src_val, query_ts, lag_ms: int = 0) -> np.ndarray:
    src_ts = np.asarray(src_ts)
    src_val = np.asarray(src_val, dtype=float)
    idx = np.searchsorted(src_ts, np.asarray(query_ts) - lag_ms, side="right") - 1
    out = np.where(idx >= 0, src_val[np.clip(idx, 0, None)], np.nan)
    return out


# {
#   "責務": {"walk_forward_direction": "その日より前だけで、信号×結果の累積が正なら+1、負なら-1、まだ足りなければ0にする(逐次の向き)"},
#   "引数": {"sig": "信号", "ret_bp": "結果(bp)", "min_n": "向きを決めるのに要る標本数"},
#   "戻り値": {"direction": "各日の向き(その日の値は使わない)"}
# }
def walk_forward_direction(sig, ret_bp, min_n: int = 60) -> np.ndarray:
    sig = np.nan_to_num(np.asarray(sig, dtype=float))
    ret = np.nan_to_num(np.asarray(ret_bp, dtype=float))
    cum = np.concatenate([[0.0], np.cumsum(np.sign(sig) * ret)[:-1]])
    n = np.concatenate([[0], np.cumsum(sig != 0)[:-1]])
    return np.where(n >= min_n, np.sign(cum), 0.0)


# {
#   "責務": {"positions": "信号の符号と向きから、建玉(+1/-1/0)を作る。信号が閾値以下かNaNなら見送り"},
#   "引数": {"sig": "信号", "direction": "向き(スカラーか日ごとの配列)", "thr": "信号の絶対値の閾値"},
#   "戻り値": {"pos": "建玉"}
# }
def positions(sig, direction=1.0, thr: float = 0.0) -> np.ndarray:
    sig = np.asarray(sig, dtype=float)
    ok = np.isfinite(sig) & (np.abs(np.nan_to_num(sig)) > thr)
    return np.where(ok, np.sign(np.nan_to_num(sig)) * direction, 0.0)


# {
#   "責務": {"pnl_after_cost": "建玉と結果から、費用後の損益(bp)と稼働の印を出す"},
#   "引数": {"pos": "建玉", "ret_bp": "建てた間の値動き(bp)", "cost_bp": "往復の費用(bp。スプレッド+手数料)"},
#   "戻り値": {"pnl": "損益(見送りは0)", "active": "建てた日"}
# }
def pnl_after_cost(pos, ret_bp, cost_bp: float):
    pos = np.asarray(pos, dtype=float)
    ret = np.nan_to_num(np.asarray(ret_bp, dtype=float))
    act = pos != 0
    return np.where(act, pos * ret - cost_bp, 0.0), act


# {
#   "責務": {"normal_p": "平均が0という仮説の両側p値(正規近似)"},
#   "引数": {"x": "稼働日の損益"}, "戻り値": {"p": "p値。標本が3未満なら1"}
# }
def normal_p(x) -> float:
    x = np.asarray(x, dtype=float)
    if len(x) < 3 or x.std() == 0:
        return 1.0
    t = x.mean() / (x.std(ddof=1) / sqrt(len(x)))
    return float(2 * (1 - 0.5 * (1 + erf(abs(t) / sqrt(2)))))


# {
#   "責務": {"daily_sum": "足(時間)ごとの損益を、日の番号ごとに足して、日ごとの損益と稼働の印にする"},
#   "引数": {"days": "足ごとの日の番号", "pnl": "足ごとの損益", "act": "足ごとの稼働"},
#   "戻り値": {"ud": "日の番号(昇順)", "dp": "日損益", "da": "その日に1回でも建てたか"}
# }
def daily_sum(days, pnl, act):
    ud, inv = np.unique(np.asarray(days), return_inverse=True)
    dp = np.bincount(inv, np.asarray(pnl, dtype=float), minlength=len(ud))
    da = np.bincount(inv, np.asarray(act, dtype=float), minlength=len(ud)) > 0
    return ud, dp, da


# {
#   "責務": {"shift_p": "信号を循環シフトして(関係を壊して)平均損益を比べる検定。自己相関のある結果に強い"},
#   "引数": {"pos": "建玉", "ret_bp": "結果", "cost_bp": "費用", "runs": "回数", "seed": "乱数の種"},
#   "戻り値": {"p": "実際の平均以上になった割合(片側、+1補正)"}
# }
def shift_p(pos, ret_bp, cost_bp: float, runs: int = 400, seed: int = 0, days=None) -> float:
    pos = np.asarray(pos, dtype=float)
    n = len(pos)
    if n < 30 or (pos != 0).sum() < 10:
        return 1.0
    rng = np.random.default_rng(seed)

    def mean_of(ps):
        p, a = pnl_after_cost(ps, ret_bp, cost_bp)
        if days is not None:
            _, p, a = daily_sum(days, p, a)
        return p[a].mean() if a.any() else -np.inf

    obs = mean_of(pos)
    hits = 0
    for _ in range(runs):
        s = int(rng.integers(max(5, n // 20), n - max(5, n // 20)))
        if mean_of(np.roll(pos, s)) >= obs:
            hits += 1
    return (hits + 1) / (runs + 1)


# {
#   "責務": {"Report": "1つの関係の測定結果(複数の指標と補正後の有意性)"},
#   "フィールド": {"name": "関係の名前", "n": "稼働日数", "mean_bp": "平均bp/日", "gross_bp": "費用を引く前の平均", "win": "日勝率", "win_low": "Wilson下限", "sharpe": "日シャープ", "ann_sharpe": "年換算", "worst_bp": "最悪の日", "max_dd_bp": "最大DD", "half1": "前半の平均bp", "half2": "後半の平均bp", "recent": "直近窓ごとの(平均bp, 日勝率, 稼働日数)", "p_t": "t検定のp", "p_shift": "循環シフトのp", "p_bonf": "Bonferroni補正後(max(p_t,p_shift)×k)", "corr": "信号と結果の相関", "hit": "符号の的中率"}
# }
@dataclass
class Report:
    name: str
    n: int
    mean_bp: float
    gross_bp: float
    win: float
    win_low: float
    sharpe: float
    ann_sharpe: float
    worst_bp: float
    max_dd_bp: float
    half1: float
    half2: float
    recent: dict
    p_t: float
    p_shift: float
    p_bonf: float
    corr: float
    hit: float


# {
#   "責務": {"evaluate": "信号と結果から、建玉・費用後損益・複数の指標を一式で測る"},
#   "引数": {"name": "名前", "sig": "信号(結果より前に確定したもの)", "ret_bp": "建てた間の値動き(bp)", "cost_bp": "往復費用(bp)", "direction": "向き", "thr": "閾値", "k_tests": "試した関係の数(Bonferroni用)", "per_year": "年の稼働日の目安(年換算用)"},
#   "戻り値": {"report": "Report", "pnl": "日損益(daysを渡した時は日ごと、その日の番号は戻り値の4つ目)", "active": "稼働の印", "days": "日損益の日の番号(daysなしなら None)"}
# }
def evaluate(
    name, sig, ret_bp, cost_bp, direction=1.0, thr=0.0, k_tests=1, per_year=250, days=None
):
    sig = np.asarray(sig, dtype=float)
    ret = np.asarray(ret_bp, dtype=float)
    pos = positions(sig, direction, thr)
    pnl, act = pnl_after_cost(pos, ret, cost_bp)
    gross_all = pos * np.nan_to_num(ret)
    if days is not None:  # 足ごとの取引を日ごとに足す。以降の指標は日単位
        ud, pnl, act = daily_sum(days, pnl, act)
        _, gross_all, _ = daily_sum(days, gross_all, pos != 0)
    x = pnl[act]
    n = len(x)
    if n < 5:
        rep = Report(name, n, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, {}, 1, 1, 1, 0, 0)
        return rep, pnl, act, (ud if days is not None else None)
    m = daily_metrics(pnl, act)
    h = n // 2
    rec = {}
    for w in (90, 180, 365):
        if n > w:
            y = x[-w:]
            rec[w] = (float(y.mean()), float((y > 0).mean()), w)
    gross = float(gross_all[act].mean())
    ok = np.isfinite(sig) & np.isfinite(ret)
    corr = (
        float(np.corrcoef(sig[ok], ret[ok])[0, 1]) if ok.sum() > 10 and sig[ok].std() > 0 else 0.0
    )
    bar = pos != 0
    hit = float((pos[bar] * np.sign(np.nan_to_num(ret[bar])) > 0).mean())
    pt = normal_p(x)
    # 平均が正でない関係は、検定の計算を省く(p=1)。正の時だけ、補正後に届く細かさの回数(3000)で調べる
    ps = shift_p(pos, ret, cost_bp, runs=3000, days=days) if m["mean_bp"] > 0 else 1.0
    rep = Report(
        name, n, m["mean_bp"], gross, m["win_rate"], m["win_low"], m["sharpe"],
        m["sharpe"] * sqrt(per_year), m["worst_bp"], m["max_dd_bp"], float(x[:h].mean()),
        float(x[h:].mean()), rec, pt, ps, min(1.0, max(pt, ps) * k_tests), corr, hit,
    )  # fmt: skip
    return rep, pnl, act, (ud if days is not None else None)


# {
#   "責務": {"to_stream": "日損益を、統合器が読む流れ(Stream)にする。日の番号は日本時間7:00境の取引日"},
#   "引数": {"name": "流れの名前", "group": "仲間", "days": "取引日の番号", "pnl": "日損益", "active": "稼働の印"},
#   "戻り値": {"stream": "稼働日だけを持つStream"}
# }
def to_stream(name: str, group: str, days, pnl, active) -> Stream:
    d = np.asarray(days)[np.asarray(active)]
    p = np.asarray(pnl, dtype=float)[np.asarray(active)]
    return Stream(name, group, d.astype(np.int64), p, np.ones(len(d), dtype=np.int64))


# {
#   "責務": {"wilson_text": "日勝率とWilson下限の文字列"},
#   "引数": {"wins": "勝った日数", "n": "稼働日数"}, "戻り値": {"text": "例 61.2%(下限55%)"}
# }
def wilson_text(wins: int, n: int) -> str:
    lo, _ = wilson(wins, n)
    return f"{wins / max(n, 1) * 100:.1f}%(下限{lo * 100:.0f}%)"
