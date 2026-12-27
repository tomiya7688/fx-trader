# {
#   "責務": {
#     "sizing": "金額(予算・1回の割合・レバレッジ・日の損失上限・ケリーの分数)の感度を測る純粋関数。影響の模擬、予算の格子の走査、ケリー、最適域の探索"
#   },
#   "補足": [
#     "損益の単位は円。取引ごとの損益はbp(建玉の円×1e-4×bp)で受ける",
#     "日の損失上限は、試す予算Bに対する割合です(B=基準予算10万円なら、基準予算の割合と同じ)",
#     "影響は約定の列を歩く模擬です。板そのものではなく、約定した分だけが見える下限の厚みです"
#   ]
# }
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

# 影響を測る建玉の大きさ(円)
GRID_JPY = (10_000, 30_000, 100_000, 300_000, 1_000_000, 3_000_000, 10_000_000, 30_000_000)
# 約定の列が尽きた時の、尽きた分が倍になるごとの追加の滑り(bp)。仮定
TAIL_BP = 1.0
# ケリーを使い始める最小の取引数と、それ未満の大きさの比
KELLY_MIN_TRADES = 30
KELLY_WARM_MULT = 0.5
KELLY_FLOOR_MULT = 0.1


# {
#   "責務": {"walk_fill_bp": "約定の列を歩いて、建玉の大きさで取る時の不利な滑り(bp)を返す"},
#   "処理": [
#     "入る約定kから、同じ側の約定を時刻順にwalk_s秒まで歩く",
#     "必要な数量(円÷価格)を、歩いた約定の数量で順に埋め、加重平均の価格を出す",
#     "列が尽きたら、尽きた分の比率の2を底とする対数×TAIL_BPを足す"
#   ],
#   "引数": {
#     "t": "約定の時刻(秒、昇順)", "p": "価格", "q": "数量", "buy": "買い側の約定か(bool配列)",
#     "k": "入る約定の番号", "notional_jpy": "建玉の円", "walk_s": "歩く時間の幅(秒)"
#   },
#   "戻り値": {"slip_bp": "最初の約定の価格に対する不利な方向の滑り(bp)。0以上とは限らない"}
# }
def walk_fill_bp(t, p, q, buy, k: int, notional_jpy: float, walk_s: float = 1.0) -> float:
    need = notional_jpy / p[k]
    side = buy[k]
    got = cost = 0.0
    i, n = k, len(t)
    while i < n and t[i] - t[k] <= walk_s and got < need:
        if buy[i] == side:
            take = min(q[i], need - got)
            got += take
            cost += take * p[i]
        i += 1
    if got <= 0:
        return 0.0
    vwap = cost / got
    sign = 1.0 if side else -1.0
    slip = sign * (vwap / p[k] - 1.0) * 1e4
    if got < need:
        slip += TAIL_BP * float(np.log2(need / got))
    return float(slip)


# {
#   "責務": {"interp_slip_bp": "取引ごとの滑りの表(格子の大きさごと)から、任意の大きさの滑りを対数軸で補間する"},
#   "引数": {"notional": "建玉の円(配列)", "row": "格子ごとの滑り(bp)", "grid": "格子の円"},
#   "戻り値": {"slip": "滑り(bp、配列)。格子の外は端の値で止める"}
# }
def interp_slip_bp(notional, row, grid: Sequence[float] = GRID_JPY):
    x = np.log(np.maximum(np.asarray(notional, dtype=float), 1.0))
    return np.interp(x, np.log(np.asarray(grid, dtype=float)), np.asarray(row, dtype=float))


# {
#   "責務": {"min_viable_budget": "最小数量のために、1回の建玉が成立する最小の日の予算(円)を返す"},
#   "引数": {"min_qty": "最小数量", "price": "価格(円)", "frac": "1回の割合", "leverage": "倍率"},
#   "戻り値": {"budget": "この予算未満では、1回の建玉が最小数量に届かない"}
# }
def min_viable_budget(min_qty: float, price: float, frac: float, leverage: float) -> float:
    return min_qty * price / (frac * leverage)


# {
#   "責務": {"kelly_multiplier": "過去の取引(費用後)から、ケリーの分数に応じた建玉の縮小率(0.1〜1)を返す"},
#   "処理": [
#     "平均の下側(平均-標準誤差)÷分散を、予算に対する全ケリーの倍率とする",
#     "分数×全ケリー÷上限の倍率を、0.1〜1に切る。取引が少ない間は0.5"
#   ],
#   "引数": {
#     "n": "取引数(配列)", "s": "1単位あたりの収益率の合計(配列)", "ss": "同じ二乗和(配列)",
#     "kelly_frac": "ケリーの分数(配列)", "cap_lev": "1回の上限の倍率=割合×レバレッジ(配列)"
#   },
#   "戻り値": {"mult": "縮小率(配列)"}
# }
def kelly_multiplier(n, s, ss, kelly_frac, cap_lev):
    n = np.asarray(n, dtype=float)
    nn = np.maximum(n, 2.0)
    mu = s / nn
    var = np.maximum(ss / nn - mu**2, 1e-12)
    lcb = np.maximum(mu - np.sqrt(var / nn), 0.0)
    full = lcb / var
    m = np.clip(kelly_frac * full / cap_lev, KELLY_FLOOR_MULT, 1.0)
    return np.where(n < KELLY_MIN_TRADES, KELLY_WARM_MULT, m)


# {
#   "責務": {"Grid": "試す設定の組(各配列は同じ長さ)"},
#   "フィールド": {
#     "budget": "日の予算(円)", "frac": "1回の割合", "lev": "レバレッジ", "cap": "日の損失上限(予算に対する割合)",
#     "kelly": "ケリーの分数"
#   }
# }
@dataclass(frozen=True)
class Grid:
    budget: np.ndarray
    frac: np.ndarray
    lev: np.ndarray
    cap: np.ndarray
    kelly: np.ndarray

    def __len__(self) -> int:
        return len(self.budget)


# {
#   "責務": {"make_grid": "各軸の値の全組み合わせからGridを作る"},
#   "引数": {"budgets": "予算", "fracs": "割合", "levs": "倍率", "caps": "損失上限", "kellys": "ケリーの分数"},
#   "戻り値": {"grid": "Grid"}
# }
def make_grid(budgets, fracs, levs, caps, kellys) -> Grid:
    m = np.meshgrid(budgets, fracs, levs, caps, kellys, indexing="ij")
    a = [x.ravel().astype(float) for x in m]
    return Grid(*a)


# {
#   "責務": {"_require_finite": "数値の入力にNaN・inf(非有限の値)が無いかを確かめ、あれば止める"},
#   "処理": ["非有限の要素が1つでもあれば、名前つきのValueErrorを出す。NaNは比較で黙って偽になり、建玉や残高へ黙って伝わるため入口で弾く"],
#   "引数": {"name": "入力の名前(エラー文に出す)", "arr": "検査する配列(数値、スカラーも可)"},
#   "戻り値": []
# }
def _require_finite(name: str, arr) -> None:
    if not np.all(np.isfinite(np.asarray(arr, dtype=float))):
        raise ValueError(f"{name} に NaN または inf が含まれています。入力を確かめてください")


# {
#   "責務": {"simulate_trades": "取引の列(1回ごとの損益bp・滑りの表)に、金額の規則を当てはめた日ごとの円の損益を返す"},
#   "処理": [
#     "1取引ごとに、建玉=割合×予算×倍率×ケリー縮小率×規則の倍率を、最小数量・刻みで丸める",
#     "最小数量に届かない取引は見送る(縮めた結果だけが届かない時は最小数量で建てる)。費用=滑り+両側の手数料。日の損失が上限に達したら、その日は止める",
#     "規則rule: fixed(固定)、recent(直近5日が負なら半分、正なら1.25倍)、streak(3連敗で半分)、abstain(直近10日の平均が0以下なら0.25倍)"
#   ],
#   "引数": {
#     "day": "取引日の番号(整数)", "pnl_bp": "取引ごとの損益(bp、費用前の約定価格どうし)", "px": "価格(円)",
#     "slips": "取引×格子の滑り(bp、往復)", "fee_bp": "片道の手数料(bp、取引ごとの配列も可)", "min_qty": "最小数量(同)", "step": "数量の刻み(同)",
#     "grid": "試す設定", "rule": "規則の名前", "sizes_jpy": "slipsの格子の円"
#   },
#   "戻り値": {"days": "日の番号(昇順)", "pnl": "日×設定の円の損益", "traded": "設定ごとの建てた数", "skipped": "設定ごとの見送った数"}
# }
def simulate_trades(
    day, pnl_bp, px, slips, fee_bp, min_qty, step, grid: Grid, rule="fixed", sizes_jpy=GRID_JPY
):
    day = np.asarray(day)
    days = np.unique(day)
    c = len(grid)
    # 手数料・最小数量・刻みは、スカラーでも取引ごとの配列(銘柄別)でもよい
    fee_bp, min_qty, step = (
        np.broadcast_to(np.asarray(v, dtype=float), day.shape) for v in (fee_bp, min_qty, step)
    )
    # NaN・infが1つでも入ると、ケリーの縮小率が汚れて以後の取引が黙って見送られるため、最初に弾く
    for name, arr in (
        ("損益(pnl_bp)", pnl_bp),
        ("価格(px)", px),
        ("滑り(slips)", slips),
        ("手数料(fee_bp)", fee_bp),
        ("最小数量(min_qty)", min_qty),
        ("刻み(step)", step),
    ):
        _require_finite(name, arr)
    cap_n = grid.frac * grid.budget * grid.lev
    cap_loss = grid.cap * grid.budget
    cap_lev = grid.frac * grid.lev
    n = np.zeros(c)
    s = np.zeros(c)
    ss = np.zeros(c)
    consec = np.zeros(c)
    traded = np.zeros(c)
    skipped = np.zeros(c)
    out = np.zeros((len(days), c))
    for di, d in enumerate(days):
        idx = np.where(day == d)[0]
        rm = np.ones(c)
        if rule == "recent" and di >= 5:
            r5 = out[di - 5 : di].sum(0)
            rm = np.where(r5 < 0, 0.5, 1.25)
        elif rule == "abstain" and di >= 10:
            rm = np.where(out[di - 10 : di].mean(0) <= 0, 0.25, 1.0)
        day_pnl = np.zeros(c)
        stopped = np.zeros(c, bool)
        for i in idx:
            m = kelly_multiplier(n, s, ss, grid.kelly, cap_lev)
            if rule == "streak":
                rm = np.where(consec >= 3, 0.5, 1.0)
            notional = cap_n * m * rm
            qty = np.floor(notional / px[i] / step[i]) * step[i]
            # ケリー等で縮めた結果が最小数量に届かなくても、上限が最小数量以上なら最小数量で建てる
            qty = np.where((qty < min_qty[i]) & (cap_n / px[i] >= min_qty[i]), min_qty[i], qty)
            ok = (qty >= min_qty[i]) & ~stopped
            notional = qty * px[i]
            slip = interp_slip_bp(notional, slips[i], sizes_jpy)
            net = pnl_bp[i] - slip - 2.0 * fee_bp[i]
            pnl = np.where(ok, net * 1e-4 * notional, 0.0)
            day_pnl += pnl
            r = net * 1e-4
            seen = ~stopped  # ケリーの推定は、建てた取引だけでなく見た取引すべてから学ぶ
            n += seen
            s += np.where(seen, r, 0.0)
            ss += np.where(seen, r * r, 0.0)
            consec = np.where(ok, np.where(net < 0, consec + 1, 0), consec)
            traded += ok
            skipped += ~ok & ~stopped
            stopped |= day_pnl <= -cap_loss
        out[di] = day_pnl
    return days, out, traded, skipped


# {
#   "責務": {"simulate_daily": "日ごとのbpの流れ(1単位あたり)に金額の規則を当てはめた、日ごとの円の損益を返す"},
#   "処理": ["稼働日の損益に NaN・inf があれば ValueError", "日の建玉=割合×予算×倍率×ケリー縮小率。日の損失は上限で止める(日の中の順序は不明なので、負けは上限で切る)"],
#   "引数": {"pnl_bp": "日ごとの損益(bp、1回あたり×回数の合計)", "active": "稼働日か", "grid": "試す設定", "unit_trades": "1日の同時の建玉数"},
#   "戻り値": {"pnl": "日×設定の円の損益"}
# }
def simulate_daily(pnl_bp, active, grid: Grid, unit_trades: float = 1.0):
    x = np.asarray(pnl_bp, dtype=float)
    # 稼働日の値だけを使うので、稼働していない日の非有限の値は検査しない
    _require_finite("日の損益(pnl_bp、稼働日)", x[np.asarray(active, bool)])
    cap_lev = grid.frac * grid.lev
    cap_loss = grid.cap * grid.budget
    n = np.zeros(len(grid))
    s = np.zeros(len(grid))
    ss = np.zeros(len(grid))
    out = np.zeros((len(x), len(grid)))
    for i, v in enumerate(x):
        if not active[i]:
            continue
        m = kelly_multiplier(n, s, ss, grid.kelly, cap_lev)
        notional = cap_lev * grid.budget * m * unit_trades
        out[i] = np.maximum(v * 1e-4 * notional, -cap_loss)
        r = v * 1e-4
        n += 1
        s += r
        ss += r * r
    return out


# {
#   "責務": {"ruin_probability": "日の損益の標本から、数日の模擬で累積の損失が予算に達する確率を返す"},
#   "処理": ["日の損益を重複ありで引き、horizon日の累積の最小が -budget 以下になる割合を数える。5日ブロックで引く"],
#   "引数": {"daily": "日×設定の円の損益", "budget": "設定ごとの予算", "horizon": "日数", "runs": "試行数", "seed": "乱数"},
#   "戻り値": {"p": "設定ごとの破産の確率"}
# }
def ruin_probability(
    daily, budget, horizon: int = 60, runs: int = 400, seed: int = 0, block: int = 5
):
    daily = np.asarray(daily, dtype=float)
    nd = len(daily)
    if nd < block + 1:
        return np.zeros(daily.shape[1])
    rng = np.random.default_rng(seed)
    nb = -(-horizon // block)
    starts = rng.integers(0, nd - block + 1, size=(runs, nb))
    idx = (starts[:, :, None] + np.arange(block)).reshape(runs, -1)[:, :horizon]
    cum = np.cumsum(daily[idx], axis=1)
    return (cum.min(axis=1) <= -np.asarray(budget)[None, :]).mean(axis=0)


# {
#   "責務": {"summarize_days": "日×設定の円の損益から、複数の指標を設定ごとに出す"},
#   "処理": ["合計、日平均、日勝率とWilson下限、日シャープ、最悪の日、最大ドローダウン、破産の確率、前半・後半・直近の日平均"],
#   "引数": {"daily": "日×設定の円の損益", "budget": "設定ごとの予算", "recent": "直近の日数"},
#   "戻り値": {"metrics": "指標名→設定ごとの配列の辞書"}
# }
def summarize_days(daily, budget, recent: int = 30):
    d = np.asarray(daily, dtype=float)
    nd = len(d)
    wins = (d > 0).sum(0)
    z = NormalDist().inv_cdf(0.975)
    p = wins / max(nd, 1)
    den = 1 + z * z / max(nd, 1)
    centre = p + z * z / (2 * max(nd, 1))
    spread = z * np.sqrt(p * (1 - p) / max(nd, 1) + z * z / (4 * max(nd, 1) ** 2))
    lower = (centre - spread) / den
    sd = d.std(0, ddof=1) if nd > 1 else np.zeros(d.shape[1])
    eq = np.cumsum(d, axis=0)
    dd = (np.maximum.accumulate(np.vstack([np.zeros(d.shape[1]), eq]), axis=0)[1:] - eq).max(0)
    h = nd // 2
    return {
        "total": d.sum(0),
        "mean_day": d.mean(0),
        "win": p,
        "win_low": lower,
        "sharpe": np.where(sd > 0, d.mean(0) / np.where(sd > 0, sd, 1), 0.0),
        "worst": d.min(0),
        "maxdd": dd,
        "ruin": ruin_probability(d, budget),
        "first_half": d[:h].mean(0) if h else np.zeros(d.shape[1]),
        "second_half": d[h:].mean(0),
        "recent": d[-recent:].mean(0),
    }


# {
#   "責務": {"pareto_optimum": "複数の指標で、最適域を順位の集約とパレートで選ぶ(1つの指標で決めない)"},
#   "処理": [
#     "指標: 日平均(大)、日勝率の下限(大)、最悪の日(大)、破産の確率(小)、最大ドローダウン(小)、日シャープ(大)",
#     "各指標の順位の平均が小さい設定を上位とし、すべての指標で他に劣らない設定(パレート)に印を付ける"
#   ],
#   "引数": {"metrics": "summarize_daysの結果", "mask": "候補にしてよい設定(bool配列)"},
#   "戻り値": {"rank": "順位の平均(小さいほど良い。候補外はinf)", "pareto": "パレート最適のbool配列"}
# }
def pareto_optimum(metrics, mask=None):
    keys = [
        ("mean_day", 1),
        ("win_low", 1),
        ("worst", 1),
        ("ruin", -1),
        ("maxdd", -1),
        ("sharpe", 1),
    ]
    c = len(metrics["total"])
    mask = np.ones(c, bool) if mask is None else np.asarray(mask, bool)
    mat = np.column_stack([metrics[k] * sgn for k, sgn in keys])
    cand = np.where(mask)[0]
    rank = np.full(c, np.inf)
    if len(cand) == 0:
        return rank, np.zeros(c, bool)
    sub = mat[cand]
    ranks = np.argsort(np.argsort(-sub, axis=0), axis=0)
    rank[cand] = ranks.mean(1)
    pareto = np.zeros(c, bool)
    for a, i in enumerate(cand):
        dom = np.all(sub >= sub[a], axis=1) & np.any(sub > sub[a], axis=1)
        pareto[i] = not dom.any()
    return rank, pareto


# {
#   "責務": {"daily_yen_summary": "統合の日ごとのbp損益を、予算・割合・倍率・上限・ケリーで円に直して、主な指標を返す(integrate --budget用)"},
#   "引数": {
#     "pnl_bp": "日ごとの損益(bp)", "active": "稼働日", "budget": "日の予算(円)", "frac": "1回の割合",
#     "lev": "倍率", "cap": "日の損失上限(予算に対する割合)", "kelly": "ケリーの分数"
#   },
#   "戻り値": {"metrics": "指標名→数値の辞書(円)"}
# }
def daily_yen_summary(pnl_bp, active, budget, frac, lev, cap, kelly):
    g = make_grid([budget], [frac], [lev], [cap], [kelly])
    yen = simulate_daily(pnl_bp, active, g)
    keep = np.asarray(active, bool)
    m = summarize_days(yen[keep], g.budget)
    return {k: float(v[0]) for k, v in m.items()}
