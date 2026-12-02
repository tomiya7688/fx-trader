"""日単位の外部要因の研究: 原油・ドル指数・株・金利・VIX・恐怖指数などが、先行遅行の規則の日の損益を説明するか。

木のモデルに日単位の値を混ぜると、同じ日の取引が同じ値を持つため日を暗記する(外部要因ありが負けた原因の仮説)。
そこで標本を日(約330)にそろえ、少数の特徴の線形モデルで、事前に決めた手順で測る。設計: docs/features/external-factors.md
"""

import argparse
import datetime as dt
import json
import sqlite3
import sys
import tomllib
from pathlib import Path

import numpy as np
from scipy import stats

SLIP_BP = 1.0
LOOK, HOLD, THR = 3600, 300, 24.0
LAG_DAYS = 2  # 公表の遅れを見込み、2日前の値までを使う
DAY0 = 20454  # 2026-01-01の日番号
N_DAYS = 334  # 2026-11-30まで

# (系列名, 変換) 変換: retN=N日の対数収益率, chgN=N日の差分, lvl=水準
FEATURES = [
    ("DCOILWTICO", "ret1"), ("DCOILWTICO", "ret5"), ("OVXCLS", "lvl"), ("VIXCLS", "lvl"),
    ("VIXCLS", "chg1"), ("DTWEXBGS", "ret1"), ("DTWEXBGS", "ret5"), ("SP500", "ret1"),
    ("SP500", "ret5"), ("NIKKEI225", "ret1"), ("DGS10", "chg1"), ("DGS2", "chg1"),
    ("T10Y2Y", "lvl"), ("T10YIE", "chg1"), ("DFII10", "chg1"), ("NFCI", "lvl"),
    ("BAMLH0A0HYM2", "chg1"), ("crypto_fng", "lvl"), ("stablecoin_total_usd", "ret1"),
]  # fmt: skip


# {
#   "責務": {"load_series": "外部データの系列を、日番号と値の配列として読む"},
#   "処理": ["値がNULLの行を除き、日付の昇順で返す"],
#   "引数": {"db": "external.sqlite3のパス", "series_id": "系列名"},
#   "戻り値": ["(日番号の配列, 値の配列)。日番号は1970-01-01からの日数"]
# }
def load_series(db: Path, series_id: str):
    con = sqlite3.connect(db)
    rows = con.execute(
        "select date, value from series where series_id=? and value is not null order by date",
        (series_id,),
    ).fetchall()
    con.close()
    d = np.array([(dt.date.fromisoformat(r[0][:10]) - dt.date(1970, 1, 1)).days for r in rows])
    return d, np.array([float(r[1]) for r in rows])


# {
#   "責務": {"macro_matrix": "各日dについて、d-LAG_DAYS日以前の最新の値から特徴を作る(未来を使わない)"},
#   "処理": ["最新の値が10日より古い日はNaN", "shiftを渡すとさらに過去へずらす(対照用)"],
#   "引数": {"db": "パス", "days": "日番号の配列", "shift": "ずらす日数"},
#   "戻り値": ["(日数×特徴数の行列, 特徴名の列)"]
# }
def macro_matrix(db: Path, days: np.ndarray, shift: int = 0):
    cols, names, cache = [], [], {}
    for sid, kind in FEATURES:
        if sid not in cache:
            cache[sid] = load_series(db, sid)
        d, v = cache[sid]
        out = np.full(days.size, np.nan)
        k = int(kind[-1]) if kind[-1].isdigit() else 0
        for i, day in enumerate(days):
            end = day - LAG_DAYS - shift
            j = np.searchsorted(d, end, side="right") - 1
            if j < 6 or end - d[j] > 10:
                continue
            prev = np.searchsorted(d, d[j] - k, side="right") - 1
            if kind.startswith("ret"):
                out[i] = np.log(v[j] / v[prev]) if v[j] > 0 and v[prev] > 0 else np.nan
            elif kind.startswith("chg"):
                out[i] = v[j] - v[prev]
            else:
                out[i] = v[j]
        cols.append(out)
        names.append(f"{sid}:{kind}")
    return np.stack(cols, 1), names


# {
#   "責務": {"circular_p": "2系列の順位相関の有意確率を、時間をずらす置換(循環シフト)で出す(日の系列の依存を保つ)"},
#   "引数": {"x": "特徴", "y": "損益", "n_perm": "置換回数", "rng": "乱数"},
#   "戻り値": ["(相関, 両側の有意確率)"]
# }
def circular_p(x, y, n_perm, rng):
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size < 60 or np.ptp(x) == 0:
        return float("nan"), 1.0
    r = stats.spearmanr(x, y)[0]
    null = np.array(
        [
            stats.spearmanr(np.roll(x, int(rng.integers(10, x.size - 10))), y)[0]
            for _ in range(n_perm)
        ]
    )
    return float(r), float((np.abs(null) >= abs(r)).mean())


# {
#   "責務": {"bh": "Benjamini-Hochbergの補正後の有意確率(q値)を返す"},
#   "引数": {"p": "有意確率の配列"},
#   "戻り値": ["q値の配列"]
# }
def bh(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    q = p[order] * p.size / (np.arange(p.size) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.minimum(q, 1.0)
    return out


# {
#   "責務": {"walk_forward_ridge": "月ごとに、その月より前の日だけでリッジ回帰を学習し、その月の日を予想する"},
#   "処理": ["特徴は学習の平均・標準偏差で標準化", "NaNの特徴は0(平均)で埋める"],
#   "引数": {"x": "日×特徴", "y": "日の損益", "month_of": "日ごとの月番号", "alpha": "リッジの強さ", "min_days": "最小の学習日数"},
#   "戻り値": ["予想(作れない日はNaN)"]
# }
def walk_forward_ridge(x, y, month_of, alpha, min_days=60):
    pred = np.full(y.size, np.nan)
    for m in np.unique(month_of):
        te = month_of == m
        tr = (month_of < m) & np.isfinite(y) & np.isfinite(x).all(1)
        if tr.sum() < min_days:
            continue
        mu, sd = x[tr].mean(0), x[tr].std(0) + 1e-9
        a = (x[tr] - mu) / sd
        w = np.linalg.solve(a.T @ a + alpha * np.eye(a.shape[1]), a.T @ (y[tr] - y[tr].mean()))
        pred[te] = np.nan_to_num((x[te] - mu) / sd, nan=0.0) @ w + y[tr].mean()
    return pred


# {
#   "責務": {"main": "日の損益の表を作り、特徴ごとの相関(補正つき)と、開始ゲートの比較を出して保存する"},
#   "引数": [],
#   "戻り値": [],
#   "副作用": ["結果のJSONを書く"]
# }
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trades", type=Path, required=True)
    ap.add_argument("--db", type=Path, default=Path("data/external.sqlite3"))
    ap.add_argument("--config", type=Path, default=Path("config/xlag_trades.toml"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--alpha", type=float, default=100.0)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = tomllib.loads(args.config.read_text(encoding="utf-8"))
    items = [s for s in cfg["symbols"] if (args.trades / f"{s['name']}.npz").exists()]
    per = np.zeros((len(items), N_DAYS))
    for k, it in enumerate(items):
        z = np.load(args.trades / f"{it['name']}.npz")
        m = (z["thr"] >= THR) & (z["look"] == LOOK) & (z["hold"] == HOLD)
        net = z["pnl_bp"] - 2.0 * it["fee_bp_side"] - SLIP_BP
        d = z["signal_s"][m] // 86400 - DAY0
        ok = (d >= 0) & (d < N_DAYS)
        np.add.at(per[k], d[ok], net[m][ok])
    total = per.sum(0)
    days = np.arange(DAY0, DAY0 + N_DAYS)
    month_of = np.array([(dt.date(1970, 1, 1) + dt.timedelta(days=int(x))).month for x in days])
    x, names = macro_matrix(args.db, days)
    xp, _ = macro_matrix(args.db, days, shift=7)
    rng = np.random.default_rng(0)
    res: dict = {"days": N_DAYS, "symbols": [i["name"] for i in items], "features": names}

    # A: 特徴とその日の損益(全銘柄の合計・銘柄別)の順位相関。時間をずらす置換で検定し、BH補正
    rows = []
    for j, name in enumerate(names):
        for label, y in [("合計", total)] + [(it["name"], per[k]) for k, it in enumerate(items)]:
            r, p = circular_p(x[:, j], y, 300, rng)
            rows.append((name, label, r, p))
    q = bh([r[3] for r in rows])
    res["correlations"] = [
        {"feature": a, "target": b, "rho": c, "p": d, "q_bh": float(e)}
        for (a, b, c, d), e in zip(rows, q, strict=True)
    ]
    res["n_tests"] = len(rows)
    res["n_q_below_0.1"] = int((q < 0.1).sum())

    # B: 日の損益を、その日より前の情報だけで予想し、予想が負の日は建てない(開始ゲート)
    def gate_report(pred):
        open_ = np.where(np.isfinite(pred), pred > 0, True)
        kept = total[open_]
        r = {
            "closed_days": int((~open_).sum()),
            "sum_bp": float(kept.sum()),
            "win_lose_zero": [int((kept > 0).sum()), int((kept < 0).sum()), int((kept == 0).sum())],
        }
        sums = []
        for _ in range(500):
            shut = np.zeros(N_DAYS, dtype=bool)
            shut[rng.choice(N_DAYS, int((~open_).sum()), replace=False)] = True
            sums.append(float(total[~shut].sum()))
        r["random_mean_bp"] = float(np.mean(sums))
        r["random_p95_bp"] = float(np.percentile(sums, 95))
        return r

    res["all_days"] = {
        "sum_bp": float(total.sum()),
        "win_lose_zero": [int((total > 0).sum()), int((total < 0).sum()), int((total == 0).sum())],
    }
    prev = np.concatenate([[0.0], total[:-1]])
    mean5 = np.array([total[max(0, i - 5) : i].mean() if i else 0.0 for i in range(N_DAYS)])
    own = np.stack([prev, mean5], 1)
    sets = {
        "自分の直近の損益だけ": own,
        "外部要因だけ": x,
        "外部要因を7日ずらす": xp,
        "外部要因+直近の損益": np.concatenate([own, x], 1),
    }
    res["gate"] = {}
    for label, mat in sets.items():
        pred = walk_forward_ridge(mat, total, month_of, args.alpha)
        ok = np.isfinite(pred)
        ic = float(stats.spearmanr(pred[ok], total[ok])[0]) if ok.sum() > 30 else None
        res["gate"][label] = {"ic": ic, **gate_report(pred)}
    args.out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"全日 {res['all_days']}  検定{res['n_tests']}件、補正後q<0.1は{res['n_q_below_0.1']}件")
    for r in sorted(res["correlations"], key=lambda r: r["q_bh"])[:10]:
        print(
            f"  {r['feature']:28s} {r['target']:5s} rho{r['rho']:+.2f} p{r['p']:.3f} q{r['q_bh']:.2f}"
        )
    for k, v in res["gate"].items():
        print(
            f"  ゲート[{k}] IC{v['ic']} 閉{v['closed_days']}日 合計{v['sum_bp']:.0f}bp "
            f"勝敗0{v['win_lose_zero']} ランダム平均{v['random_mean_bp']:.0f} p95 {v['random_p95_bp']:.0f}"
        )


if __name__ == "__main__":
    main()
