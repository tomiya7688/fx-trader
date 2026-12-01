# ruff: noqa: E501
# {
#   "責務": {"scenes": "場面別の分析。時間帯(日本時間)、曜日、月、年、銘柄、値動きの水準、トレンド/レンジ、イベント前後ごとに、件数・平均・t値と、試した数で補正したp値を出す"},
#   "補足": ["t値は同じ日をまとめた頑健な標準誤差です(同じ日の取引は独立でないため)", "補正は、場面の族の中の数と、全場面の数の両方のBonferroniです"]
# }
import numpy as np

from fx_trader.analysis.core import cluster_t, day_index, jst_parts, two_sided_p
from fx_trader.predict.timeweight import decay_weights

DOW = ["月", "火", "水", "木", "金", "土", "日"]


# {
#   "責務": {"_terciles": "値を3分位で 低/中/高 のラベルにする。nanは空文字"},
#   "引数": {"x": "数値の配列", "names": "3つのラベル"},
#   "戻り値": {"labels": "文字列の配列"}
# }
def _terciles(x, names=("低", "中", "高")) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    out = np.full(len(x), "", dtype=object)
    m = np.isfinite(x)
    if m.sum() < 3:
        return out
    a, b = np.percentile(x[m], [100 / 3, 200 / 3])
    out[m & (x <= a)] = names[0]
    out[m & (x > a) & (x <= b)] = names[1]
    out[m & (x > b)] = names[2]
    return out


# {
#   "責務": {"scene_keys": "取引から、場面の族ごとのラベル配列を作る"},
#   "引数": {"tr": "Trades", "event_window_min": "イベント前後の窓(分)"},
#   "戻り値": {"families": "族の名前→ラベル配列(文字列)。使えない族は含めない"}
# }
def scene_keys(tr, event_window_min: float = 60.0) -> dict[str, np.ndarray]:
    fam: dict[str, np.ndarray] = {}
    parts = jst_parts(tr.ts_ms)
    if tr.time_resolved:
        fam["時間帯(日本時間)"] = np.array([f"{h:02d}時" for h in parts["hour"]], dtype=object)
        fam["曜日"] = np.array([DOW[d] for d in parts["dow"]], dtype=object)
    fam["月"] = np.array([f"{m:02d}月" for m in parts["month"]], dtype=object)
    fam["年"] = np.array([str(y) for y in parts["year"]], dtype=object)
    if len(np.unique(tr.sym)) > 1:
        fam["銘柄"] = tr.sym.astype(object)
    if "vol" in tr.extra and np.isfinite(tr.extra["vol"]).any():
        fam["値動きの水準"] = _terciles(tr.extra["vol"], ("低ボラ", "中ボラ", "高ボラ"))
    if "trend" in tr.extra and np.isfinite(tr.extra["trend"]).any():
        fam["トレンド/レンジ"] = _terciles(tr.extra["trend"], ("レンジ", "中間", "トレンド"))
    if "event_min" in tr.extra and np.isfinite(tr.extra["event_min"]).any():
        e = tr.extra["event_min"]
        lab = np.full(len(e), "", dtype=object)
        ok = np.isfinite(e)
        lab[ok] = "イベントから遠い"
        lab[ok & (e < 0) & (e >= -event_window_min)] = "イベント前"
        lab[ok & (e >= 0) & (e <= event_window_min)] = "イベント後"
        fam["イベント前後"] = lab
    return fam


# {
#   "責務": {"scene_report": "場面ごとの表と、強い場面・弱い場面の一覧を作る"},
#   "処理": ["族ごと・ラベルごとに件数、平均、勝率、日クラスタのt値、p値を求める", "件数が min_n 未満は検定しない", "族内の数と全体の数でBonferroni補正する"],
#   "引数": {"tr": "Trades", "min_n": "検定する最小件数", "alpha": "水準", "event_window_min": "イベントの窓", "halflife_days": "減衰つきの平均・勝率の半減期(日)"},
#   "戻り値": {"result": "families(族→行の配列)、tested(検定した数)、strongest、weakest、alpha"}
# }
def scene_report(
    tr,
    min_n: int = 30,
    alpha: float = 0.05,
    event_window_min: float = 60.0,
    halflife_days: float = 180.0,
) -> dict:
    net = tr.net
    days = day_index(tr.ts_ms)
    fams = scene_keys(tr, event_window_min)
    weights = decay_weights(tr.ts_ms, float(np.max(tr.ts_ms)), halflife_days)
    out, flat = {}, []
    for name, keys in fams.items():
        rows = []
        for lab in sorted({k for k in keys if k != ""}):
            m = keys == lab
            n = int(m.sum())
            row = {
                "label": lab,
                "n": n,
                "mean": float(net[m].mean()),
                "median": float(np.median(net[m])),
                "win_rate": float((net[m] > 0).mean()),
                # 減衰つき(半減期 halflife_days、最後の取引が基準)。全期間の値と並べて、場面の強さが今も続くかを見る
                "mean_decayed": float(np.average(net[m], weights=weights[m])),
                "win_rate_decayed": float(np.average(net[m] > 0, weights=weights[m])),
            }
            if n >= min_n:
                ct = cluster_t(net[m], days[m])
                row.update(t=ct["t"], p=two_sided_p(ct["t"]), tested=True)
            else:
                row.update(t=float("nan"), p=float("nan"), tested=False)
            rows.append(row)
        k_fam = sum(r["tested"] for r in rows)
        for r in rows:
            r["p_family"] = min(1.0, r["p"] * k_fam) if r["tested"] else float("nan")
        out[name] = rows
        flat += [(name, r) for r in rows if r["tested"]]
    k_all = len(flat)
    for _name, r in flat:
        r["p_all"] = min(1.0, r["p"] * k_all)
        r["significant"] = bool(r["p_all"] < alpha)
    ranked = sorted(flat, key=lambda x: x[1]["t"] if np.isfinite(x[1]["t"]) else 0.0)

    # {
    #   "責務": {"pick": "(族, 行)の並びを、報告用の辞書の並びにする"},
    #   "引数": {"items": "(族の名前, 行)の配列"},
    #   "戻り値": {"rows": "辞書の配列"}
    # }
    def pick(items):
        return [
            {"family": f, **{k: r[k] for k in ("label", "n", "mean", "t", "p_all")}}
            for f, r in items
        ]

    return {
        "families": out, "tested": k_all, "alpha": alpha,
        "strongest": pick(ranked[::-1][:5]), "weakest": pick(ranked[:5]),
        "significant_count": sum(1 for _, r in flat if r["significant"]),
    }  # fmt: skip
