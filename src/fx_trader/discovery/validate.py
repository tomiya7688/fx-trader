# {
#   "責務": {"validate": "見つけた規則を、費用後・前半後半・年別・約定遅れ・Bonferroniで検証し、未来を使わない逐次の成績も出す"},
#   "補足": [
#     "位置(pos)は +1(買い)、-1(売り)、0(建てない)。損益は pos×先のリターン − 費用×|pos| (bp)",
#     "t値は日ごとに足した損益で出す(同じ日の行の相関を除く)。取引の無い日も0として数える",
#     "逐次の評価は、四半期の始めまでのデータだけで特徴を選び、その四半期を取引する"
#   ]
# }
from dataclasses import dataclass

import numpy as np

from fx_trader.discovery.dataset import Dataset
from fx_trader.discovery.stats import day_sums, day_t, winsor

COST_BP = 2.0  # 往復(暗号資産。docs/features/research-structure-scan.md と同じ前提)


# {
#   "責務": {"Report": "規則1本の検証結果"},
#   "フィールド": {
#     "n": "取引数", "net_bp": "1取引の費用後の平均(bp)", "hit": "取引の勝率", "t": "日でまとめたt値",
#     "day_win": "取引のあった日の勝率", "t_first/t_second": "前半・後半のt", "years": "年ごとの費用後の平均",
#     "net_delay": "約定遅れを4本(20分)にした時の1取引の平均", "net_cost15": "費用1.5倍の時の平均"
#   }
# }
@dataclass
class Report:
    n: int
    net_bp: float
    hit: float
    t: float
    day_win: float
    t_first: float
    t_second: float
    years: dict
    net_delay: float
    net_cost15: float

    def line(self) -> str:
        ys = ",".join(f"{k}:{v:+.1f}" for k, v in self.years.items())
        return (
            f"n={self.n} net={self.net_bp:+.2f}bp hit={self.hit:.3f} t={self.t:.2f} "
            f"前半t={self.t_first:.2f} 後半t={self.t_second:.2f} 遅れ20分={self.net_delay:+.2f} "
            f"費用1.5倍={self.net_cost15:+.2f} 日勝率={self.day_win:.3f} 年別[{ys}]"
        )


# {
#   "責務": {"evaluate": "位置の列から、費用後の損益の検証結果を作る"},
#   "引数": {"ds": "Dataset", "pos": "位置(-1,0,1)", "key": "(H,遅れ)", "cost": "往復費用bp"},
#   "戻り値": {"rep": "Report"}
# }
def evaluate(ds: Dataset, pos: np.ndarray, key=(12, 1), cost: float = COST_BP) -> Report:
    y = ds.y[key]
    ok = (pos != 0) & np.isfinite(y)
    gross = np.where(ok, pos * np.clip(y, *np.nanquantile(y, [0.001, 0.999])), 0.0)
    net = np.where(ok, gross - cost, 0.0)
    all_days = np.unique(ds.day)
    _, t, _ = day_t(net, ds.day, all_days)
    mid = all_days[len(all_days) // 2]
    f = ds.day < mid
    _, t1, _ = day_t(net[f], ds.day[f], all_days[all_days < mid])
    _, t2, _ = day_t(net[~f], ds.day[~f], all_days[all_days >= mid])
    s, ud = day_sums(net, ds.day)
    act = np.bincount(np.searchsorted(ud, ds.day[ok]), minlength=len(ud)) > 0
    year = 1970 + (ds.ts_ms // 31_556_952_000)
    years = {}
    for yv in np.unique(year[ok]):
        m = ok & (year == yv)
        if m.sum() >= 30:
            years[int(yv)] = float(net[m].mean())
    d4 = (key[0], 4) if (key[0], 4) in ds.y else key
    yd = ds.y[d4]
    okd = (pos != 0) & np.isfinite(yd)
    nd = (
        float((pos[okd] * np.clip(yd[okd], *np.nanquantile(yd, [0.001, 0.999])) - cost).mean())
        if okd.any()
        else float("nan")
    )
    return Report(
        int(ok.sum()),
        float(net[ok].mean()) if ok.any() else 0.0,
        float((gross[ok] > cost).mean()) if ok.any() else 0.0,
        t,
        float((s[act] > 0).mean()) if act.any() else 0.0,
        t1,
        t2,
        years,
        nd,
        float((gross[ok] - 1.5 * cost).mean()) if ok.any() else 0.0,
    )


# {
#   "責務": {"quarter_edges": "判断時点を四半期に分ける境界の添字"},
#   "戻り値": {"q": "各行の四半期番号"}
# }
def quarter_id(ts_ms: np.ndarray) -> np.ndarray:
    d = ts_ms.astype("datetime64[ms]")
    y = d.astype("datetime64[Y]").astype(int) + 1970
    m = d.astype("datetime64[M]").astype(int) % 12
    return y * 4 + m // 3


# {
#   "責務": {"walk_forward_scan": "四半期ごとに、それ以前だけで特徴を総当たりで選び、次の四半期を取引する(全探索手順の逐次評価)"},
#   "引数": {"ds": "Dataset", "key": "(H,遅れ)", "topk": "使う特徴数", "tail": "取引する分位(上位の割合)", "embargo_rows": "学習の終わりを削る行数"},
#   "戻り値": {"pos": "位置", "picks": "四半期ごとの選んだ特徴"}
# }
def walk_forward_scan(
    ds: Dataset, key=(12, 1), topk: int = 5, tail: float = 0.1, min_train_q: int = 6
):
    X, y = ds.X, ds.y[key]
    q = quarter_id(ds.ts_ms)
    uq = np.unique(q)
    pos = np.zeros(len(y))
    picks = {}
    yw = np.nan_to_num(winsor(y))
    for qi in range(min_train_q, len(uq)):
        tr = (q < uq[qi]) & (ds.ts_ms < ds.ts_ms[q == uq[qi]].min() - 8 * 3_600_000)
        te = q == uq[qi]
        Xt = X[tr]
        qs = np.nanquantile(Xt, np.linspace(0, 1, 101), axis=0)  # 学習側の分位だけで順位にする

        def tr_rank(M, qs=qs):
            Z = np.full(M.shape, np.nan, dtype=np.float32)
            for j in range(M.shape[1]):
                col = M[:, j]
                ok = np.isfinite(col)
                Z[ok, j] = np.searchsorted(qs[:, j], col[ok]) / 50.0 - 1.0
            return np.clip(Z, -1, 1)

        Ztr = tr_rank(Xt)
        ytr = yw[tr]
        okx = np.isfinite(Ztr)
        ic = (np.nan_to_num(Ztr) * ytr[:, None]).sum(0) / np.maximum(okx.sum(0), 1)
        sd = (np.nan_to_num(Ztr) ** 2 * ytr[:, None] ** 2).mean(0) ** 0.5
        score = np.abs(ic) / (sd / np.sqrt(np.maximum(okx.sum(0), 1)) + 1e-9)
        score[okx.sum(0) < 5000] = 0
        top = np.argsort(-score)[:topk]
        sg = np.sign(ic[top])
        Zte = np.nan_to_num(tr_rank(X[te])[:, top])
        s_te = (Zte * sg).sum(1)
        s_tr = (np.nan_to_num(Ztr[:, top]) * sg).sum(1)
        thr = np.quantile(np.abs(s_tr), 1 - tail)
        p = np.where(np.abs(s_te) >= thr, np.sign(s_te), 0.0)
        pos[te] = p
        picks[int(uq[qi])] = [
            ds.names[j] + ("+" if g > 0 else "-") for j, g in zip(top, sg, strict=True)
        ]
    return pos, picks
