# ruff: noqa: E501
# {
#   "責務": {"combos": "単独では弱い手法・指標を、合意・条件付き・確率の合成・メタラベル・直列・反対の誤り・銘柄間で組み合わせる再利用部品と、その評価"},
#   "補足": [
#     "向き(dir)は +1(買い)、-1(売り)、0(建てない)の整数の配列です。点数(score)は、正なら上、負なら下を予想する連続値です",
#     "しきい値・標準化・係数は、呼び出し側が渡す学習の行だけから決めます。この部品は未来の行を見ません",
#     "損益の単位は、1単位を建てた時の費用後のbpです。取引日は integration/streams.py の trading_day に合わせます"
#   ]
# }
from __future__ import annotations

from collections.abc import Sequence
from math import erf, sqrt

import numpy as np

from fx_trader.predict import criteria

_DAY_MS = 86_400_000


# {
#   "責務": {"direction_from_score": "点数の大きさがしきい値以上の行だけ、点数の符号を向きにする"},
#   "引数": {"score": "点数の配列(欠けはNaN)", "thr": "しきい値(絶対値)"},
#   "戻り値": {"dir": "int8の向きの配列。欠けと、しきい値未満は0"}
# }
def direction_from_score(score, thr: float) -> np.ndarray:
    s = np.asarray(score, dtype=float)
    d = np.where(np.abs(s) >= thr, np.sign(s), 0.0)
    return np.nan_to_num(d).astype(np.int8)


# {
#   "責務": {"agree": "合意(AND)。全部の手法が建て、向きが一致した行だけ、その向きで建てる"},
#   "引数": {"dirs": "向きの配列の並び(2本以上)"},
#   "戻り値": {"dir": "合意した向き。1つでも0か、向きが割れれば0"},
#   "エラー": {"ValueError": "2本未満の時"}
# }
def agree(dirs: Sequence[np.ndarray]) -> np.ndarray:
    if len(dirs) < 2:
        raise ValueError("合意には2本以上の向きが要ります")
    a = np.asarray(dirs[0], dtype=np.int8)
    ok = a != 0
    for d in dirs[1:]:
        d = np.asarray(d, dtype=np.int8)
        ok &= d == a
    return np.where(ok, a, 0).astype(np.int8)


# {
#   "責務": {"conditional": "条件付き。場面の条件が真の行だけ、手法の向きで建てる"},
#   "引数": {"direction": "手法の向き", "mask": "場面の真偽の配列(欠けは偽として扱う)"},
#   "戻り値": {"dir": "条件が偽の行を0にした向き"}
# }
def conditional(direction: np.ndarray, mask) -> np.ndarray:
    return np.where(np.asarray(mask, dtype=bool), direction, 0).astype(np.int8)


# {
#   "責務": {"rank_normalize": "点数を、基準の行の分布の中での順位(-1から+1)に直す"},
#   "引数": {"score": "点数", "ref": "基準の行の点数(学習の行だけ)"},
#   "戻り値": {"rank": "順位を2倍して1を引いた値。0が中央。欠けはNaN"}
# }
def rank_normalize(score, ref) -> np.ndarray:
    r = np.sort(np.asarray(ref, dtype=float)[np.isfinite(ref)])
    s = np.asarray(score, dtype=float)
    out = np.full(s.shape, np.nan)
    ok = np.isfinite(s)
    out[ok] = 2.0 * np.searchsorted(r, s[ok]) / max(len(r), 1) - 1.0
    return out


# {
#   "責務": {"rank_average": "確率の合成の1つ。点数を順位に直して平均する"},
#   "引数": {"scores": "点数の並び", "refs": "それぞれの基準の行の点数の並び(同じ順)"},
#   "戻り値": {"score": "順位の平均(-1から+1)。1つでも欠けならNaN"}
# }
def rank_average(scores: Sequence[np.ndarray], refs: Sequence[np.ndarray]) -> np.ndarray:
    return np.mean([rank_normalize(s, r) for s, r in zip(scores, refs, strict=True)], axis=0)


# {
#   "責務": {"serial_pullback": "直列。トレンドの向きの中での逆張り(押し目)のタイミングだけ建てる"},
#   "処理": ["トレンドの向きと、逆張りの向きを比べる", "逆張りの向きがトレンドと逆(=トレンドの中の押し・戻り)の時、トレンドの向きで建てる"],
#   "引数": {"trend": "トレンドの向き", "pullback": "短期の動きの向き(+1は直近に上がった)"},
#   "戻り値": {"dir": "トレンドの向き。トレンドと同じ向きの短期の動きの時と、どちらかが0の時は0"}
# }
def serial_pullback(trend: np.ndarray, pullback: np.ndarray) -> np.ndarray:
    ok = (trend != 0) & (pullback == -trend)
    return np.where(ok, trend, 0).astype(np.int8)


# {
#   "責務": {"cross_symbol_lead": "銘柄間。先行する銘柄の点数を、時刻をそろえて遅れる銘柄の行へ移す"},
#   "引数": {"lead_ts": "先行銘柄の行の時刻", "lead_score": "先行銘柄の点数", "target_ts": "対象の銘柄の行の時刻"},
#   "戻り値": {"score": "対象の各行の時刻に一致する先行銘柄の点数。無ければNaN"}
# }
def cross_symbol_lead(lead_ts, lead_score, target_ts) -> np.ndarray:
    lead_ts = np.asarray(lead_ts)
    order = np.argsort(lead_ts)
    ts = lead_ts[order]
    sc = np.asarray(lead_score, dtype=float)[order]
    pos = np.searchsorted(ts, target_ts)
    pos = np.clip(pos, 0, len(ts) - 1)
    hit = ts[pos] == np.asarray(target_ts)
    return np.where(hit, sc[pos], np.nan)


# {
#   "責務": {"net_pnl": "向きと先のリターンから、費用後の損益(bp)を求める"},
#   "引数": {"direction": "向き", "fwd_ret": "先のリターン(対数、小数)", "cost_bp": "往復の費用(bp)"},
#   "戻り値": {"pnl": "建てた行は 向き×リターン×1万−費用。建てない行は0"}
# }
def net_pnl(direction: np.ndarray, fwd_ret, cost_bp: float) -> np.ndarray:
    d = np.asarray(direction)
    y = np.nan_to_num(np.asarray(fwd_ret, dtype=float))
    return np.where(d != 0, d * y * 1e4 - cost_bp, 0.0)


# {
#   "責務": {"error_correlation": "2つの手法の誤りの相関(的中=1、外れ=0の相関)を、両方が建てた行で測る"},
#   "引数": {"dir_a": "手法Aの向き", "dir_b": "手法Bの向き", "fwd_ret": "先のリターン"},
#   "戻り値": {"corr": "相関。負なら、反対の誤りをする組。両方が建てた行が30未満ならNaN"}
# }
def error_correlation(dir_a, dir_b, fwd_ret) -> float:
    m = (dir_a != 0) & (dir_b != 0) & np.isfinite(fwd_ret)
    if m.sum() < 30:
        return float("nan")
    ha = (dir_a[m] * fwd_ret[m] > 0).astype(float)
    hb = (dir_b[m] * fwd_ret[m] > 0).astype(float)
    if ha.std() == 0 or hb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ha, hb)[0, 1])


# {
#   "責務": {"MetaLabeler": "メタラベリング。手法Aの合図が当たるかを、特徴Bから予測するロジスティック回帰"},
#   "フィールド": {"mu": "学習の行の特徴の平均", "sd": "標準偏差", "model": "学習済みのモデル"},
#   "補足": ["学習は呼び出し側が渡す行だけ。四半期ごとなど、過去の行で作り直して使います"]
# }
class MetaLabeler:
    # {
    #   "責務": {"fit": "合図が出た学習の行で、的中(1)か外れ(0)を学習する"},
    #   "引数": {"x": "特徴(行×列)", "hit": "的中の0/1", "c": "正則化の強さ(小さいほど強い)"},
    #   "戻り値": {"self": "学習済みの自分"}
    # }
    def fit(self, x, hit, c: float = 0.05) -> MetaLabeler:
        from sklearn.linear_model import LogisticRegression

        x = np.asarray(x, dtype=float)
        self.mu = x.mean(0)
        self.sd = x.std(0) + 1e-9
        self.model = LogisticRegression(C=c, max_iter=300).fit((x - self.mu) / self.sd, hit)
        return self

    # {
    #   "責務": {"predict_hit": "各行で、合図が当たる確率を返す"},
    #   "引数": {"x": "特徴(行×列)"},
    #   "戻り値": {"p": "的中の確率"}
    # }
    def predict_hit(self, x) -> np.ndarray:
        return self.model.predict_proba((np.asarray(x, dtype=float) - self.mu) / self.sd)[:, 1]


# {
#   "責務": {"meta_direction": "メタラベル。合図の向きを、当たる確率がしきい値以上の行だけ採用する"},
#   "引数": {"direction": "手法Aの向き", "p_hit": "当たる確率", "thr": "採用の下限(0.5より大きい)"},
#   "戻り値": {"dir": "採用した向き。他は0"}
# }
def meta_direction(direction: np.ndarray, p_hit, thr: float) -> np.ndarray:
    return np.where((direction != 0) & (np.asarray(p_hit) >= thr), direction, 0).astype(np.int8)


# {
#   "責務": {"daily_sum": "行ごとの損益を、取引日ごとに合計する"},
#   "引数": {"pnl": "行ごとの損益", "ts_ms": "行の損益の確定時刻(UTCミリ秒)", "first_day": "日の番号の起点", "n_days": "日数"},
#   "戻り値": {"(sum, count)": "日ごとの合計と、建てた行数(損益が0でない行)"},
#   "補足": ["範囲外の日は両端の日に寄せます(範囲外の行の損益は0にして渡す前提)"]
# }
def daily_sum(pnl, ts_ms, first_day: int, n_days: int):
    day = ((np.asarray(ts_ms, dtype=np.int64) + 2 * 3_600_000) // _DAY_MS - first_day).clip(
        0, n_days - 1
    )
    p = np.asarray(pnl, dtype=float)
    return np.bincount(day, p, n_days), np.bincount(day, (p != 0).astype(float), n_days)


# {
#   "責務": {"day_stats": "日ごとの損益から、日勝率・日シャープ・最悪の日・日のt値を求める"},
#   "処理": ["取引のあった日(建てた行数>0)だけを数える", "日のt値は 平均÷(標準偏差÷√日数)"],
#   "引数": {"daily": "日ごとの損益(bp)", "count": "日ごとの建てた行数"},
#   "戻り値": {"stats": "days, win, sharpe, worst, mean, t の辞書"}
# }
def day_stats(daily, count) -> dict[str, float]:
    x = np.asarray(daily, dtype=float)[np.asarray(count) > 0]
    n = len(x)
    if n < 2:
        return {
            "days": n,
            "win": float("nan"),
            "sharpe": float("nan"),
            "worst": float("nan"),
            "mean": float("nan"),
            "t": float("nan"),
        }
    sd = x.std(ddof=1)
    sh = x.mean() / sd if sd > 0 else float("nan")
    return {
        "days": n,
        "win": float((x > 0).mean()),
        "sharpe": float(sh),
        "worst": float(x.min()),
        "mean": float(x.mean()),
        "t": float(sh * sqrt(n)) if sd > 0 else float("nan"),
    }


# {
#   "責務": {"bonferroni_p": "t値の片側のp値を、試した数で補正する(Bonferroni)"},
#   "引数": {"t": "t値(正規近似)", "trials": "試した数"},
#   "戻り値": {"p": "min(1, 片側p × 試した数)"}
# }
def bonferroni_p(t: float, trials: int) -> float:
    if not np.isfinite(t):
        return 1.0
    p = 0.5 * (1.0 - erf(t / sqrt(2.0)))
    return float(min(1.0, p * max(trials, 1)))


# {
#   "責務": {"walk_forward_pick": "未来を使わない選択。期間ごとに、それ以前の日の成績が最良の候補を選び、その期間の損益を返す"},
#   "処理": ["期間の番号の昇順に進む", "それ以前の日で、建てた日が min_days 以上の候補のうち、日シャープ・平均・日勝率のWilson下限の順位の集約(criteria.select_multi)で最良のものを選ぶ", "選んだ候補のその期間の日損益を結果に並べる"],
#   "引数": {"daily": "候補×日の損益", "count": "候補×日の建てた行数", "period": "日ごとの期間の番号(昇順)", "min_days": "選ぶ条件の稼働日数", "warm": "最初に見送る期間の数"},
#   "戻り値": {"(pnl, cnt, picks)": "日ごとの損益と建てた行数(見送りの期間は0)、期間ごとに選んだ候補の番号(無ければ-1)"}
# }
def walk_forward_pick(
    daily: np.ndarray, count: np.ndarray, period: np.ndarray, min_days: int = 20, warm: int = 2
):
    k, n = daily.shape
    out = np.zeros(n)
    cnt = np.zeros(n)
    picks: dict[int, int] = {}
    for qi, q in enumerate(np.unique(period)):
        cur = period == q
        if qi < warm:
            picks[int(q)] = -1
            continue
        past = period < q
        act = count[:, past] > 0
        n_act = act.sum(1)
        m = np.where(act, daily[:, past], 0.0).sum(1) / np.maximum(n_act, 1)
        v = np.where(act, (daily[:, past] - m[:, None]) ** 2, 0.0).sum(1) / np.maximum(n_act - 1, 1)
        sh = np.where((n_act >= min_days) & (v > 0), m / np.sqrt(v + 1e-12), -np.inf)
        # シャープだけでなく、平均と日勝率のWilson下限も合わせ、順位の集約で選ぶ
        wins = ((daily[:, past] > 0) & act).sum(1)
        cols = np.column_stack([sh, m, wilson_lower(wins, n_act)])
        valid = np.isfinite(sh)
        j = criteria.select_multi(cols, valid)[0]
        if not np.isfinite(sh[j]):
            picks[int(q)] = -1
            continue
        picks[int(q)] = j
        out[cur] = daily[j, cur]
        cnt[cur] = count[j, cur]
    return out, cnt, picks


# {
#   "責務": {"wilson_lower": "日勝率のWilson下限(片側95%)を、配列のまま求める"},
#   "引数": {"wins": "勝った日数(配列可)", "days": "稼働日数(配列可)", "z": "正規分布の点(既定1.645)"},
#   "戻り値": {"lower": "下限。稼働日数が0なら0"}
# }
def wilson_lower(wins, days, z: float = 1.645):
    n = np.asarray(days, dtype=float)
    nn = np.maximum(n, 1.0)
    p = np.asarray(wins, dtype=float) / nn
    d = 1 + z * z / nn
    r = (p + z * z / (2 * nn) - z * np.sqrt(p * (1 - p) / nn + z * z / (4 * nn * nn))) / d
    return np.where(n < 1, 0.0, r)


# {
#   "責務": {"forward_select": "個数に上限を置かない前向き貪欲選択。日勝率のWilson下限・合計の日シャープ・平均の順位の集約(criteria.select_multi)で、流れを1本ずつ足す"},
#   "処理": ["各流れを過去の標準偏差で割って、リスクをそろえる", "合計の日損益が正の日の割合(稼働日だけ)の下限が、最も上がる流れを足す", "下限が最大だった個数までを返す(個数は自動。個数の決定は下限、足す流れの選択は複数指標)"],
#   "引数": {"daily": "流れ×日の損益", "count": "流れ×日の取引数", "kmax": "試す個数の上限(計算量のため)"},
#   "戻り値": {"(chosen, scores)": "選んだ流れの番号(足した順、最良の個数まで)と、各個数での下限"},
#   "補足": ["選択に使う日は、呼び出し側が過去の日だけに切って渡します"]
# }
def forward_select(daily: np.ndarray, count: np.ndarray, kmax: int = 40):
    sd = np.array(
        [
            np.std(r[c > 0], ddof=1) if (c > 0).sum() > 1 else np.nan
            for r, c in zip(daily, count, strict=True)
        ]
    )
    ok = np.isfinite(sd) & (sd > 0)
    pm = np.where(ok[:, None], daily / np.where(ok, sd, 1.0)[:, None], 0.0).T
    am = (count > 0).T.astype(float)
    cur_p = np.zeros(pm.shape[0])
    cur_a = np.zeros(pm.shape[0])
    chosen: list[int] = []
    scores: list[float] = []
    for _ in range(min(kmax, int(ok.sum()))):
        tot = cur_p[:, None] + pm
        act = (cur_a[:, None] + am) > 0
        sc = wilson_lower(((tot > 0) & act).sum(0), act.sum(0))
        sc[~ok] = -1.0
        sc[chosen] = -1.0
        # 日勝率の下限だけでなく、合計の日シャープと平均も合わせ、順位の集約で足す流れを選ぶ
        n_act = act.sum(0)
        mean = np.where(act, tot, 0.0).sum(0) / np.maximum(n_act, 1)
        var = np.where(act, (tot - mean) ** 2, 0.0).sum(0) / np.maximum(n_act - 1, 1)
        sharpe = mean / np.sqrt(var + 1e-12)
        j = criteria.select_multi(np.column_stack([sc, sharpe, mean]), sc >= 0)[0]
        chosen.append(j)
        scores.append(float(sc[j]))
        cur_p = cur_p + pm[:, j]
        cur_a = cur_a + am[:, j]
    best = int(np.argmax(scores)) + 1 if scores else 0
    return chosen[:best], scores
