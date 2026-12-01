# ruff: noqa: E501
# {
#   "責務": {"groups_report": "groups_*.py の結果のjsonから、設計書(asset-groups.md)に貼るMarkdownの表を作る"}
# }
# 使い方: python scripts/research/groups_report.py 結果のディレクトリ [section...]
import json
import sys
from pathlib import Path

import pandas as pd

D = Path(sys.argv[1])


# {
#   "責務": {"f": "数値を桁数をそろえた文字列にする(欠けは-)"}
# }
def f(x, nd=3):
    return "-" if x is None or (isinstance(x, float) and x != x) else f"{x:.{nd}f}"


# {
#   "責務": {"md": "DataFrameをMarkdownの表にする"}
# }
def md(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(out)


# {
#   "責務": {"sec_similarity": "似た値動きの説明力の表を作る"}
# }
def sec_similarity():
    d = json.load(open(D / "similarity.json"))
    s = pd.DataFrame(d["static"])
    out = []
    for p, g in s.groupby("panel"):
        g = g[g.n >= 4].copy()
        # geo_d<深さ> は、同じ群分けの層の名前の軸と同じ値になるので、重複を除く
        g["key"] = g.w.round(6).astype(str) + "|" + g.b.round(6).astype(str)
        g["dup"] = g.axis.str.match(r"geo_d\d")
        g = (
            g.sort_values(["dup", "z"], ascending=[True, False])
            .drop_duplicates("key")
            .sort_values("z", ascending=False)
        )
        t = pd.DataFrame({"軸": g.axis, "資産数": g.n, "群数": g.groups, "群内相関": g.w.map(f), "群間相関": g.b.map(f), "差": g["diff"].map(f),
                          "比": g.ratio.map(lambda x: f(x, 2)), "シルエット": g.sil.map(f), "z": g.z.map(lambda x: f(x, 1)), "p": g.p.map(f),
                          "前半差": g.diff_h1.map(f), "後半差": g.diff_h2.map(f), "直近差": g.diff_recent.map(f), "群の1期前→自分": g.grp_lag_corr.map(f)})  # fmt: skip
        out.append(f"#### {p}\n\n" + md(t.head(9)))
    dy = pd.DataFrame(d["dynamic"])
    for p, g in dy.groupby("panel"):
        g = g.sort_values("diff", ascending=False)
        t = pd.DataFrame(
            {
                "軸": g.axis,
                "評価日数": g.n_dates,
                "次の窓の差": g["diff"].map(f),
                "誤差": g.se.map(f),
                "前半": g.diff_h1.map(f),
                "後半": g.diff_h2.map(f),
                "直近": g.diff_recent.map(f),
            }
        )
        out.append(f"#### 次の窓での評価(過去の窓で決めた群): {p}\n\n" + md(t.head(10)))
    st = pd.DataFrame(d["streams"])
    if len(st):
        st = st.sort_values("diff", ascending=False)
        t = pd.DataFrame(
            {
                "軸": st.axis,
                "同群の組": st.pairs_w,
                "別群の組": st.pairs_b,
                "同群の日損益相関": st.corr_w.map(f),
                "別群": st.corr_b.map(f),
                "差": st["diff"].map(f),
            }
        )
        out.append(
            "#### 成績の似方(同じ手法・時間幅の別銘柄の流れの日損益の相関)\n\n" + md(t.head(10))
        )
    return "\n\n".join(out)


# {
#   "責務": {"sec_geo": "地理の層の表を作る"}
# }
def sec_geo():
    g = pd.DataFrame(json.load(open(D / "geo_layers.json")))
    t = pd.DataFrame({"パネル": g.panel, "層": g.layer, "資産": g.n, "群数": g.groups, "2人以上の群": g.groups_ge2, "群内": g.w.map(f), "群間": g.b.map(f), "差": g["diff"].map(f), "z": g.z.map(lambda x: f(x, 1)), "p": g.p.map(f), "前半": g.diff_h1.map(f), "後半": g.diff_h2.map(f), "直近": g.diff_recent.map(f)})  # fmt: skip
    return md(t)


# {
#   "責務": {"sec_pred": "予測の全指標の表(変種×時間幅×モデル)を作る"}
# }
def sec_pred(kind):
    r = json.load(open(D / f"pred_{kind}.json"))
    rows = []
    for k, m in r.items():
        v, mod, h = k.split("|")
        rows.append({"変種": v, "モデル": mod, "先(5分足)": int(h), "列数": m["ncols"], "件数": m["n"], "正解率": f(m["acc"], 4), "AUC": f(m["auc"], 4), "ECE": f(m["ece"], 4),
                     "上位20%正解率": f(m["c20_acc"], 4), "上位20%費用後bp": f(m["c20_net"], 2), "日勝率": f(m["c20_daywin"], 3), "日シャープ": f(m["c20_daysharpe"], 3),
                     "最悪の日bp": f(m["c20_worst"], 0), "前半bp": f(m.get("c20_h1_net"), 2), "後半bp": f(m.get("c20_h2_net"), 2), "直近365日bp": f(m.get("c20_r365_net"), 2), "直近日勝率": f(m.get("c20_r365_daywin"), 3)})  # fmt: skip
    df = pd.DataFrame(rows).sort_values(["先(5分足)", "モデル", "変種"])
    return df


# {
#   "責務": {"sec_pred_summary": "変種ごとの、基準との差の平均と改善したセル数の表を作る"}
# }
def sec_pred_summary(kind):
    """変種ごとに、基準との差を (時間幅×モデル) の全セルで平均し、改善したセルの数を数える"""
    r = json.load(open(D / f"pred_{kind}.json"))
    cells = {}
    for k, m in r.items():
        v, mod, h = k.split("|")
        cells.setdefault((mod, h), {})[v] = m
    variants = [v for v in next(iter(cells.values())) if v != "base"]
    rows = []
    keys = [
        ("acc", "正解率", 1),
        ("auc", "AUC", 1),
        ("ece", "ECE", -1),
        ("c20_acc", "上位20%正解率", 1),
        ("c20_net", "費用後bp", 1),
        ("c20_daywin", "日勝率", 1),
        ("c20_daysharpe", "日シャープ", 1),
        ("c20_r365_net", "直近365日の費用後bp", 1),
    ]
    for v in variants:
        row = {
            "変種": v,
            "列の増分": next(iter(cells.values()))[v]["ncols"]
            - next(iter(cells.values()))["base"]["ncols"],
        }
        for key, name, sign in keys:
            d = [
                c[v][key] - c["base"][key]
                for c in cells.values()
                if c[v].get(key) is not None and c["base"].get(key) is not None
            ]
            better = sum(1 for x in d if x * sign > 0)
            row[f"Δ{name}"] = f"{sum(d) / len(d):+.4f} ({better}/{len(d)})"
        rows.append(row)
    return pd.DataFrame(rows)


# {
#   "責務": {"sec_integrate": "統合の構成別の表を作る(従来との差つき)"}
# }
def sec_integrate(name):
    r = json.load(open(D / name))
    rows = []
    base = r["L0 従来(商品群←{手法,銘柄})"]
    for k, v in r.items():
        if not isinstance(v, dict) or "all" not in v:
            continue
        row = {"構成": k}
        for w in ("all", "h1", "h2", "r365", "r180", "r90"):
            m = v.get(w)
            if m and m["win_rate"] is not None:
                row[f"日勝率({w})"] = f(m["win_rate"], 3)
        row["日勝率下限(all)"] = f(v["all"]["win_low"], 3)
        row["日シャープ(all)"] = f(v["all"]["sharpe"], 3)
        row["最悪bp(all)"] = f(v["all"]["worst_bp"], 0)
        row["平均bp(all)"] = f(v["all"]["mean_bp"], 2)
        b = (
            r["ctx C0 場面なし(定数)"]
            if k.startswith("ctx ") and "ctx C0 場面なし(定数)" in r
            else base
        )
        row["日勝率差(all)"] = f(v["all"]["win_rate"] - b["all"]["win_rate"], 3)
        row["日シャープ差(all)"] = f(v["all"]["sharpe"] - b["all"]["sharpe"], 3)
        rows.append(row)
    return md(pd.DataFrame(rows).fillna("-"))


# {
#   "責務": {"sec_season": "季節の検定の表を作る"}
# }
def sec_season():
    d = json.load(open(D / "season.json"))
    e = pd.DataFrame(d["effects"]).sort_values("p")
    t = pd.DataFrame({"種別": e.kind, "資産": e.asset, "特徴": e.feature, "対象": e.family.map({"ret": "収益(bp/日)", "abs": "荒さ(絶対収益bp)"}), "効果": e.effect.map(lambda x: f(x, 2)), "t(年)": e.t.map(lambda x: f(x, 2)), "年数": e.years, "p": e.p.map(f), "q(BH)": e.q.map(f), "前半": e.h1.map(lambda x: f(x, 2)), "後半": e.h2.map(lambda x: f(x, 2)), "直近5年": e.r5.map(lambda x: f(x, 2))})  # fmt: skip
    rr = pd.DataFrame(d["rough_reg"])
    rr = rr[rr.asset != "1321.T"]
    t2 = pd.DataFrame({"資産": rr.asset, "標本": rr.n, "季節の係数": rr.coef_seasonal.map(f), "直近荒さの係数": rr.coef_trailing.map(f), "t(年でまとめ)": rr.t_cluster_year.map(lambda x: f(x, 2)), "前半": rr.coef_h1.map(f), "後半": rr.coef_h2.map(f), "直近5年": rr.coef_r5y.map(f)})  # fmt: skip
    ic = pd.DataFrame(d["ic"])
    ic = ic[ic.asset != "1321.T"]
    t3 = pd.DataFrame({"資産": ic.asset, "標本": ic.n, "IC": ic.ic.map(f), "年ごとICの平均": ic.ic_year_mean.map(f), "t(年)": ic.t_years.map(lambda x: f(x, 2)), "p": ic.p.map(f), "q": ic.q.map(f), "前半": ic.h1.map(f), "後半": ic.h2.map(f), "直近5年": ic.r5.map(f)})  # fmt: skip
    return md(t.head(16)), md(t2), md(t3), d["n_tests"]


# {
#   "責務": {"sec_leadlag": "群のキャッチアップの表を作る"}
# }
def sec_leadlag():
    d = json.load(open(D / "leadlag.json"))
    df = pd.DataFrame(d["rows"])
    df = df.sort_values("net_bp", ascending=False)
    t = pd.DataFrame({"種別": df.kind, "群": df.group, "k時間": df.k, "保有h": df.h, "閾値": df.theta, "件数": df.n, "1日あたり": df.per_day.map(lambda x: f(x, 1)), "費用前bp": df.gross_bp.map(lambda x: f(x, 2)), "費用後bp": df.net_bp.map(lambda x: f(x, 2)), "t(日)": df.t_day.map(lambda x: f(x, 2)), "q": df.q.map(f), "前半": df.net_h1.map(lambda x: f(x, 2)), "後半": df.net_h2.map(lambda x: f(x, 2)), "直近365日": df.net_r365.map(lambda x: f(x, 2)), "日勝率": df.daywin.map(f)})  # fmt: skip
    return md(t.head(12)), len(df), df


if __name__ == "__main__":
    for sec in sys.argv[2:]:
        print(f"<!-- {sec} -->")
        if sec == "similarity":
            print(sec_similarity())
        elif sec == "geo":
            print(sec_geo())
        elif sec in ("pred_sum_cr", "pred_sum_fx"):
            print(md(sec_pred_summary(sec[9:])))
        elif sec in ("pred_gbm_cr", "pred_gbm_fx"):
            df = sec_pred(sec[9:])
            df = df[df["モデル"] == "gbm"].drop(columns=["モデル"])
            print(md(df))
        elif sec in ("pred_cr", "pred_fx"):
            print(md(sec_pred(sec[5:])))
        elif sec.startswith("integrate"):
            print(sec_integrate(sec + ".json"))
        elif sec == "season":
            a, b, c, n = sec_season()
            print(a, "\n\n", b, "\n\n", c)
        elif sec == "leadlag":
            print(sec_leadlag()[0])
