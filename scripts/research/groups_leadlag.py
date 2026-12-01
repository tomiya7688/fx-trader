# ruff: noqa: E501
# {
#   "責務": {"groups_leadlag": "グループ全体が動いた直後に、グループ内の遅れる銘柄が追う(キャッチアップ)という、群を使った新しい先行遅行の流れを、時間足で測る"},
#   "補足": [
#     "合図: 群の他の銘柄のk時間の動き(尺度で割る)と自分の動きの差(grp_resid)が閾値θを超えたら、遅れている銘柄を群の動きの向きに建て、h時間持つ。群は静的な軸と、過去30日で決めた動的クラスタ。市場全体(全銘柄1群)を基準にする",
#     "費用は片道でなく往復(暗号資産2bp、円クロス1bp)。日の単位でまとめたt値、前半後半、直近365日。試した数は全部数え、BH補正する"
#   ]
# }
# 使い方: PYTHONPATH=src nice -n 10 python scripts/research/groups_leadlag.py 出力json
import json
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import groups_data as G  # noqa: E402

from fx_trader.groups import dynamic as D  # noqa: E402
from fx_trader.groups import features as GF  # noqa: E402
from fx_trader.groups.taxonomy import load_default  # noqa: E402

TAX = load_default()


# {
#   "責務": {"hourly_grid": "時間足の価格(対数)を作る。その時間の最後の5分足(:55、無ければ:50)の終値だけを使い、取引の無い時間は欠けにする"}
# }
def hourly_grid(syms):
    """時間足の価格(対数)。その時間の最後の5分足(:55、無ければ:50)の終値だけを使い、取引の無い時間は欠け(nan)にする。
    持ち越した古い価格は、群の動きを追う『遅れ』に見えて、実際は約定できない価格なので、使わない"""
    cols = {}
    for s in syms:
        c, _ = G.load5(s)
        i = c.index.values
        hr = (i // 3_600_000) * 3_600_000
        pos = (i // 300_000) % 12
        ok = (pos >= 10) & np.isfinite(c.values)
        d = pd.Series(c.values[ok], index=hr[ok])
        cols[s] = d.groupby(level=0).last()
    df = pd.DataFrame(cols).sort_index()
    grid = np.arange(df.index.min(), df.index.max() + 3_600_000, 3_600_000)
    return grid, np.log(df.reindex(grid).values.astype(float))


# {
#   "責務": {"bh": "Benjamini-Hochberg補正のq値を返す"}
# }
def bh(ps):
    ps = np.array(ps)
    o = np.argsort(ps)
    q = np.empty(len(ps))
    prev = 1.0
    n = len(ps)
    for rank, i in zip(range(n, 0, -1), o[::-1], strict=True):
        prev = min(prev, ps[i] * n / rank)
        q[i] = prev
    return q


# {
#   "責務": {"run": "群のキャッチアップの合図を、群・k・h・閾値の全組で測り、結果の行を返す"}
# }
def run(kind, syms, cost, axes):
    grid, P = hourly_grid(syms)
    if kind == "cr":
        keep = grid >= pd.Timestamp("2023-09-01").value // 1_000_000
        grid, P = grid[keep], P[keep]
    # 欠けのある行は、その銘柄の特徴・収益が欠けになるだけ(群の平均は残りの銘柄で作る)
    n = len(syms)
    r1 = np.vstack([np.full((1, n), np.nan), np.diff(P, axis=0)])
    sig = pd.DataFrame(r1).rolling(24 * 14, min_periods=24 * 5).std().shift(1).values
    rows = []
    groupings = {}
    for a in axes:
        m, _ = TAX.membership(syms, a)
        if (m.sum(0) >= 2).any():
            groupings[a] = GF.static_masks(m, len(grid))
    groupings["all(市場全体)"] = GF.static_masks(np.ones((n, 1)), len(grid))
    lab = D.dynamic_labels(
        "cluster", np.nan_to_num(r1), window=24 * 30, every=24, n_bands=2 if n <= 6 else 3
    )
    groupings["dyn_cluster"] = GF.label_masks(lab)
    for k in (1, 3):
        ck = P - np.vstack([np.full((k, n), np.nan), P[:-k]])
        z = ck / (sig * np.sqrt(k))
        for gname, masks in groupings.items():
            f = GF.group_features(z, masks)
            resid = f["grp_resid"]  # 自分 − 群(自分を除く)。負 = 自分が遅れている
            for h in (1, 3, 6):
                fwd = np.vstack([P[h:], np.full((h, n), np.nan)]) - P
                for theta in (1.0, 1.5, 2.0):
                    sg = np.where(np.abs(resid) > theta, -np.sign(resid), 0.0)
                    ok = np.isfinite(fwd) & np.isfinite(resid) & (sg != 0)
                    if ok.sum() < 200:
                        continue
                    ii, jj = np.nonzero(ok)
                    g = fwd[ii, jj] * sg[ii, jj] * 1e4
                    net = g - cost
                    day = (grid[ii] + 2 * 3_600_000) // 86_400_000
                    ud, inv = np.unique(day, return_inverse=True)
                    dp = np.bincount(inv, net)
                    dn = np.bincount(inv)
                    # 日でまとめたt(日ごとの平均)
                    dm = dp / dn
                    t_day = (
                        float(dm.mean() / (dm.std(ddof=1) / np.sqrt(len(dm)) + 1e-12))
                        if len(dm) > 5
                        else np.nan
                    )
                    p = 2 * (1 - stats.t.cdf(abs(t_day), len(dm) - 1)) if len(dm) > 5 else 1.0
                    half = grid[ii] < np.median(grid[ii])
                    rec = grid[ii] >= grid[ii].max() - 365 * 86_400_000
                    rows.append({"kind": kind, "group": gname, "k": k, "h": h, "theta": theta, "n": int(ok.sum()), "per_day": float(dn.mean()), "gross_bp": float(g.mean()), "net_bp": float(net.mean()),
                                 "t_day": t_day, "p": float(p), "net_h1": float(net[half].mean()) if half.any() else None, "net_h2": float(net[~half].mean()) if (~half).any() else None,
                                 "net_r365": float(net[rec].mean()) if rec.any() else None, "daywin": float((dp > 0).mean()), "days": int(len(dp))})  # fmt: skip
    return rows


if __name__ == "__main__":
    rows = run(
        "cr",
        ["BTC", "ETH", "SOL", "XRP"],
        2.0,
        ["ecosystem", "consensus", "mcap_band", "supply", "purpose"],
    )
    rows += run(
        "fx",
        G.FX6,
        1.0,
        [
            "ccy_economy",
            "ccy_region",
            "ccy_rate_level",
            "ccy_rate_direction",
            "ccy_intervention",
            "risk_role",
            "geo_subregion",
        ],
    )
    q = bh([r["p"] for r in rows])
    for r, x in zip(rows, q, strict=True):
        r["q"] = float(x)
    json.dump(
        {"rows": rows, "n_trials": len(rows)}, open(sys.argv[1], "w"), ensure_ascii=False, indent=1
    )
    df = pd.DataFrame(rows)
    print(
        len(df),
        "trials; net>0 & q<0.1:",
        int(((df.net_bp > 0) & (df.q < 0.1)).sum()),
        "; gross>0&t>3:",
        int(((df.gross_bp > 0) & (df.t_day > 3)).sum()),
    )
