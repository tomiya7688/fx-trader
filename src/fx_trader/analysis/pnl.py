# ruff: noqa: E501
# {
#   "責務": {"pnl": "損益の分析。期待値・分布・勝ち負けの大きさ・PF・損益分岐の正解率・費用と約定遅れの感度・MAE/MFE・保有時間"},
#   "補足": ["単位はbp。t値は同じ日をまとめた頑健な標準誤差です"]
# }
import numpy as np

from fx_trader.analysis.core import cluster_t, skew_kurt, two_sided_p

QUANTILES = (1, 5, 25, 50, 75, 95, 99)


# {
#   "責務": {"pnl_summary": "損益の要約。件数、平均、中央値、標準偏差、歪度、尖度、分位点、勝率、勝ち負けの平均と比、PF、損益分岐の正解率、日クラスタのt値"},
#   "引数": {"net": "費用後損益bp", "days": "取引日の番号(クラスタ)"},
#   "戻り値": {"result": "指標の辞書"}
# }
def pnl_summary(net, days) -> dict:
    x = np.asarray(net, dtype=float)
    n = len(x)
    if n == 0:
        return {"n": 0}
    w, lo = x[x > 0], x[x < 0]
    avg_w = float(w.mean()) if len(w) else float("nan")
    avg_l = float(-lo.mean()) if len(lo) else float("nan")
    sk, ku = skew_kurt(x)
    ct = cluster_t(x, days)
    be = avg_l / (avg_w + avg_l) if len(w) and len(lo) else float("nan")
    return {
        "n": n, "mean": float(x.mean()), "median": float(np.median(x)), "std": float(x.std()),
        "skew": sk, "excess_kurtosis": ku,
        "quantiles": {f"p{q}": float(np.percentile(x, q)) for q in QUANTILES},
        "win_rate": float((x > 0).mean()), "avg_win": avg_w, "avg_loss": avg_l,
        "win_loss_ratio": avg_w / avg_l if avg_l and avg_l > 0 else float("nan"),
        "profit_factor": float(w.sum() / -lo.sum()) if len(lo) and len(w) else float("nan"),
        "breakeven_win_rate": be, "t": ct["t"], "p": two_sided_p(ct["t"]), "clusters": ct["clusters"],
    }  # fmt: skip


# {
#   "責務": {"cost_sensitivity": "費用を k 倍にした時の平均損益・PF・勝率を返す。費用前損益と費用の列が要る"},
#   "引数": {"gross": "費用前bp", "cost": "費用bp", "mults": "倍率の並び"},
#   "戻り値": {"result": "rows(倍率ごとの mean, profit_factor, win_rate)と breakeven_mult(平均が0になる倍率)。列が無ければNone"}
# }
def cost_sensitivity(gross, cost, mults=(1.0, 1.5, 2.0, 3.0)):
    g = np.asarray(gross, dtype=float)
    c = np.asarray(cost, dtype=float)
    m = np.isfinite(g) & np.isfinite(c)
    if m.sum() == 0:
        return None
    g, c = g[m], c[m]
    rows = []
    for k in mults:
        x = g - k * c
        pos, neg = x[x > 0].sum(), -x[x < 0].sum()
        rows.append(
            {
                "mult": k,
                "mean": float(x.mean()),
                "win_rate": float((x > 0).mean()),
                "profit_factor": float(pos / neg) if neg > 0 else float("nan"),
            }
        )
    cm = float(c.mean())
    return {"rows": rows, "breakeven_mult": float(g.mean() / cm) if cm > 0 else float("nan")}


# {
#   "責務": {"lag_sensitivity": "約定遅れ(lag列)ごとの件数・平均損益・勝率を返す。lag列が無ければNone"},
#   "引数": {"lag": "遅れの列", "net": "費用後損益", "days": "日"},
#   "戻り値": {"rows": "lag, n, mean, win_rate, t の辞書の配列"}
# }
def lag_sensitivity(lag, net, days):
    lag = np.asarray(lag, dtype=float)
    net = np.asarray(net, dtype=float)
    days = np.asarray(days)
    if np.isnan(lag).all():
        return None
    rows = []
    for v in np.unique(lag[np.isfinite(lag)]):
        m = lag == v
        ct = cluster_t(net[m], days[m])
        rows.append(
            {
                "lag": float(v),
                "n": int(m.sum()),
                "mean": float(net[m].mean()),
                "win_rate": float((net[m] > 0).mean()),
                "t": ct["t"],
            }
        )
    return rows


# {
#   "責務": {"mae_mfe": "最大逆行(MAE)と最大順行(MFE)の平均・最大と、損益に対する取りこぼし(MFE-損益)の平均を返す。列が無ければNone"},
#   "引数": {"mae": "最大逆行bp(正で不利)", "mfe": "最大順行bp(正で有利)", "net": "費用後損益"},
#   "戻り値": {"result": "mae_mean, mae_max, mfe_mean, mfe_max, giveback_mean, n"}
# }
def mae_mfe(mae, mfe, net):
    mae = np.abs(np.asarray(mae, dtype=float))
    mfe = np.asarray(mfe, dtype=float)
    net = np.asarray(net, dtype=float)
    m = np.isfinite(mae) & np.isfinite(mfe)
    if m.sum() == 0:
        return None
    return {
        "n": int(m.sum()), "mae_mean": float(mae[m].mean()), "mae_max": float(mae[m].max()),
        "mfe_mean": float(mfe[m].mean()), "mfe_max": float(mfe[m].max()),
        "giveback_mean": float((mfe[m] - net[m]).mean()),
    }  # fmt: skip


# {
#   "責務": {"hold_summary": "保有時間(秒)の平均・中央値と、損益との相関を返す。列が無ければNone"},
#   "引数": {"hold_s": "保有秒", "net": "損益"},
#   "戻り値": {"result": "mean_s, median_s, corr_with_net"}
# }
def hold_summary(hold_s, net):
    from fx_trader.analysis.core import pearson

    h = np.asarray(hold_s, dtype=float)
    m = np.isfinite(h)
    if m.sum() == 0:
        return None
    return {
        "mean_s": float(h[m].mean()),
        "median_s": float(np.median(h[m])),
        "corr_with_net": pearson(h[m], np.asarray(net)[m]),
    }
