# 金額の感度の走査: 影響の曲線、予算の格子、最適域、金額の自動規則を、実データの取引と流れで測って表にする
# 使い方: python sizing_grid.py ll8_impact.csv streams_cr_fx.csv [walk秒=1|5]
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.integration.combiner import Policy, run_combiner
from fx_trader.integration.sizing import (
    GRID_JPY,
    make_grid,
    min_viable_budget,
    pareto_optimum,
    simulate_daily,
    simulate_trades,
    summarize_days,
)
from fx_trader.integration.streams import build_book, load_streams

IMP, STR = sys.argv[1], Path(sys.argv[2])
WALK = int(sys.argv[3]) if len(sys.argv) > 3 else 1
# GMOレバレッジ取引の最小数量・刻み・片道の手数料(bp)。公開API symbols(2026-12-01)
SPEC = {"BTC": (0.001, 0.001, 0.0), "ETH": (0.01, 0.01, 0.0), "SOL": (0.1, 0.1, 3.0)}
BUDGETS = [1e4, 3e4, 1e5, 3e5, 1e6, 3e6, 1e7]
FRACS = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5]
LEVS = [1.0, 1.5, 2.0]
CAPS = [0.02, 0.05, 0.10]
KELLYS = [1 / 8, 1 / 4, 1 / 2]
COLS = [f"slip_w{WALK}_{n}" for n in GRID_JPY]

d = pd.read_csv(IMP)
d = d[d.lag == 1].sort_values("ts_s").reset_index(drop=True)
d["day"] = ((d.ts_s + 7200) // 86400).astype(int)
d["jst_band"] = (((d.ts_s + 9 * 3600) % 86400) // 21600).astype(int)  # 0:0-6 1:6-12 2:12-18 3:18-24
fee = d.sym.map(lambda s: SPEC[s][2])


def line(title):
    print(f"\n## {title}")


line(
    f"1. 影響の曲線(歩く幅{WALK}秒、先行遅行 レバレッジ取引 遅れ1秒、往復の滑りbp。費用後=損益-滑り-手数料)"
)
print(
    "銘柄 取引数 入約定の数量(中央,円) 直前3秒同側(中央,円) | "
    + " ".join(f"{int(n / 1000)}千円" for n in GRID_JPY)
)
for s, g in d.groupby("sym"):
    sl = g[COLS].mean().values
    print(
        s,
        len(g),
        f"{g.q_entry_jpy.median():,.0f}",
        f"{g.prior3s_jpy.median():,.0f}",
        "| 滑り",
        " ".join(f"{x:.2f}" for x in sl),
    )
    net = g.pnl_bp.mean() - sl - 2 * SPEC[s][2]
    print(s, "  費用後の1回の平均(bp)", " ".join(f"{x:+.2f}" for x in net))
for band, name in enumerate(("0-6時", "6-12時", "12-18時", "18-24時")):
    g = d[d.jst_band == band]
    sl = g[COLS].mean().values
    print(
        f"時間帯(日本時間){name} 取引{len(g)} 総平均{g.pnl_bp.mean():+.2f} 費用後(手数料0) ",
        " ".join(f"{g.pnl_bp.mean() - x:+.2f}" for x in sl),
    )
for s in SPEC:
    g = d[d.sym == s]
    px = g.entry_px.median()
    print(
        f"最小数量{SPEC[s][0]}の円 {SPEC[s][0] * px:,.0f}。予算の下限(割合×倍率別):",
        {
            f"{f}x{L}": f"{min_viable_budget(SPEC[s][0], px, f, L):,.0f}"
            for f in (0.1, 0.5)
            for L in (1, 2)
        },
    )

grid = make_grid(BUDGETS, FRACS, LEVS, CAPS, KELLYS)
slips = d[COLS].values
mq = d.sym.map(lambda s: SPEC[s][0]).values
st = d.sym.map(lambda s: SPEC[s][1]).values
fb = fee.values


def run_lev(rule="fixed", sel=None):
    g = d if sel is None else d[sel]
    ix = g.index.values
    return simulate_trades(
        g.day.values,
        g.pnl_bp.values,
        g.entry_px.values,
        slips[ix],
        fb[ix],
        mq[ix],
        st[ix],
        grid,
        rule,
    )


days, yen, traded, skipped = run_lev()
m = summarize_days(yen, grid.budget)
rank, par = pareto_optimum(m, mask=(traded > 30))


def row(i, mm=m):
    return (
        f"予算{grid.budget[i]:,.0f} 割合{grid.frac[i]:.3f} 倍{grid.lev[i]:.1f} 上限{grid.cap[i]:.0%} ケリー{grid.kelly[i]:.3f} | "
        f"合計{mm['total'][i]:+,.0f} 日平均{mm['mean_day'][i]:+,.0f} 日勝率{mm['win'][i] * 100:.0f}%(下限{mm['win_low'][i] * 100:.0f}) "
        f"シャープ{mm['sharpe'][i]:+.2f} 最悪{mm['worst'][i]:+,.0f} DD{mm['maxdd'][i]:,.0f} 破産{mm['ruin'][i] * 100:.0f}% "
        f"前半{mm['first_half'][i]:+,.0f} 後半{mm['second_half'][i]:+,.0f} 直近{mm['recent'][i]:+,.0f} 建て{traded[i]:.0f} 見送り{skipped[i]:.0f}"
    )


line(f"2. 先行遅行(レバレッジ取引、{len(days)}日、{len(d)}取引)の予算の格子: 設定{len(grid)}通り")
print("日勝率の最大:", row(int(np.argmax(m["win"] - 1e-9 * np.arange(len(grid))))))
print("日勝率の下限の最大:", row(int(np.argmax(m["win_low"]))))
print("日平均の最大:", row(int(np.argmax(m["mean_day"]))))
print(
    "合計が正の設定数",
    int((m["total"] > 0).sum()),
    "/",
    len(grid),
    " 日勝率>=60%の設定数",
    int((m["win"] >= 0.6).sum()),
    " >=80%",
    int((m["win"] >= 0.8).sum()),
)
line("予算ごと(基準予算10万円と比べる): 各予算で順位の平均が最良の設定")
for b in BUDGETS:
    ix = np.where((grid.budget == b) & (traded > 30))[0]
    if len(ix) == 0:
        print(f"予算{b:,.0f}: 成立する設定なし(最小数量に届かない)")
        continue
    j = ix[np.argmin(rank[ix])]
    print(row(j))
line("1回の割合ごと(予算10万円、倍1.0、上限5%、ケリー1/4)")
for f in FRACS:
    ix = np.where(
        (grid.budget == 1e5)
        & (grid.frac == f)
        & (grid.lev == 1)
        & (grid.cap == 0.05)
        & (grid.kelly == 0.25)
    )[0]
    if len(ix):
        print(row(ix[0]))
line("パレート最適(順位の平均が小さい上位8)")
top = np.argsort(rank)[:8]
for j in top:
    print(("[P]" if par[j] else "   "), f"順位{rank[j]:.0f}", row(j))
n_par = int(par.sum())
print("パレート最適の数", n_par)
# 未来を使わない: 前半で最良を選び、後半で測る
h = len(days) // 2
first = days[:h]
mA = summarize_days(yen[:h], grid.budget)
rA, _ = pareto_optimum(mA, mask=(traded > 30))
j = int(np.argmin(rA))
mB = summarize_days(yen[h:], grid.budget)
print(f"前半({h}日)で選んだ最良 → 後半の成績:", row(j, mB))

line("3. 金額の自動規則(同じ設定で、固定と比べる)。全設定の中央値の差(円/日)と、各規則の最良設定")
base = m["mean_day"]
for rule in ("recent", "streak", "abstain"):
    _, y2, t2, _ = run_lev(rule)
    m2 = summarize_days(y2, grid.budget)
    ok = traded > 30
    dm = np.median((m2["mean_day"] - base)[ok])
    dw = np.median((m2["worst"] - m["worst"])[ok])
    dr = np.median((m2["ruin"] - m["ruin"])[ok])
    r2, _ = pareto_optimum(m2, mask=(t2 > 30))
    j2 = int(np.argmin(r2))
    print(
        f"[{rule}] 日平均の差の中央値{dm:+.1f}円 最悪の日の差{dw:+.1f}円 破産の差{dr * 100:+.1f}pt | 最良:",
        row(j2, m2),
    )

# 銘柄・時間帯別の最良の割合(予算10万円、倍2、上限5%、ケリー1/2)で、円の損益
line("4. 銘柄別・時間帯別の円の損益(予算10万円、割合20%、倍2、上限5%、ケリー1/4)")
one = make_grid([1e5], [0.2], [2.0], [0.05], [0.25])
for s in SPEC:
    sel = (d.sym == s).values
    g = d[sel]
    _, y3, t3, k3 = simulate_trades(
        g.day.values,
        g.pnl_bp.values,
        g.entry_px.values,
        slips[g.index.values],
        fb[g.index.values],
        mq[g.index.values],
        st[g.index.values],
        one,
    )
    mm = summarize_days(y3, one.budget)
    print(
        s,
        f"建て{t3[0]:.0f} 見送り{k3[0]:.0f} 合計{mm['total'][0]:+,.0f}円 日勝率{mm['win'][0] * 100:.0f}% 最悪{mm['worst'][0]:+,.0f}",
    )
for band, name in enumerate(("0-6時", "6-12時", "12-18時", "18-24時")):
    g = d[d.jst_band == band]
    _, y3, t3, k3 = simulate_trades(
        g.day.values,
        g.pnl_bp.values,
        g.entry_px.values,
        slips[g.index.values],
        fb[g.index.values],
        mq[g.index.values],
        st[g.index.values],
        one,
    )
    mm = summarize_days(y3, one.budget)
    print(
        name,
        f"建て{t3[0]:.0f} 見送り{k3[0]:.0f} 合計{mm['total'][0]:+,.0f}円 日勝率{mm['win'][0] * 100:.0f}%",
    )

# 流れ(日のbp)の格子: 暗号資産の予測、為替、統合(予測+先行遅行)
line("5. 日の流れの格子(1取引=割合×予算×倍の建玉。影響は含めない)")
streams = load_streams(STR)
book = build_book(streams)
names = list(book.names)
act = book.active


def agg(prefix):
    ix = [i for i, n in enumerate(names) if n.startswith(prefix)]
    a = act[:, ix].any(1)
    return book.pnl[:, ix].sum(1) / max(len(ix), 1), a


ll = d.groupby("day").pnl_bp.sum()
ll_days = np.arange(book.days.min(), book.days.max() + 1)
flows = {"暗号資産の予測(8本等配分)": agg("cr"), "為替の流れ(12本等配分)": agg("fx")}
res = run_combiner(book, Policy())
flows["統合(予測+為替の20本)"] = (res.pnl, res.active)
lx = pd.Series(0.0, index=book.days)
lx.loc[ll.index.intersection(lx.index)] = ll.loc[ll.index.intersection(lx.index)]
flows["先行遅行(日のbp、影響なし)"] = (lx.values, lx.values != 0)
for name, (x, a) in flows.items():
    yd = simulate_daily(x, a, grid)
    keep = a.astype(bool)
    keep &= np.arange(len(a)) >= 30
    mm = summarize_days(yd[keep], grid.budget)
    r, p = pareto_optimum(mm)
    j = int(np.argmin(r))
    print(
        f"[{name}] 稼働{keep.sum()}日 日勝率の最大{mm['win'].max() * 100:.0f}% 下限の最大{mm['win_low'].max() * 100:.0f}%"
    )
    t = 0
    for jj in (j, int(np.argmax(mm["mean_day"]))):
        print("  ", ("最適" if t == 0 else "日平均最大"), row(jj, mm).split(" 建て")[0])
        t += 1
Path("sizing_done").write_text("ok") if False else None
