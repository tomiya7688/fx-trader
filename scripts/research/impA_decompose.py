# 60分予測の外れの分解(銘柄・時間帯・曜日・荒さ・自信・較正・特徴・誤りの重なり・費用・先の幅)
# 使い方: python scripts/research/impA_decompose.py cr|fx [--folder 保存先] [--method logit_qt]
# 入力: method_review.py が保存した mr_{kind}_{h}_base.npz と、prepare()の特徴(feat_{kind}_12.npz)
#   特徴は method_review.prepare を呼んで作る。保存済みがあればそれを使う
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fx_trader.predict import error_decomp as ED  # noqa: E402

COST = {"cr": 2.0, "fx": 1.0}
BAR = 300_000


# {
#   "責務": {"load": "保存済みの歩進予測と、同じ行順の特徴(1本の変動・特徴行列)を読む。無ければ特徴を作って保存する"},
#   "引数": {"folder": "保存先", "kind": "cr/fx", "h": "先の幅"},
#   "戻り値": {"m": "歩進予測のnpz", "f": "特徴のnpz"},
#   "副作用": {"folder": "特徴のnpzが無ければ作る"}
# }
def load(folder, kind, h):
    m = np.load(f"{folder}mr/mr_{kind}_{h}_base.npz")
    path = f"{folder}impA/feat_{kind}_{h}.npz"
    if not os.path.exists(path):
        import method_review as MR

        X, Y, T, S, Z, names, Y0 = MR.prepare(kind, h, "base")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(path, X=X, Y=Y, T=T, S=S, Z=Z, Y0=Y0, SG=MR.LAST_SG[0], names=np.array(names))
    f = np.load(path)
    assert np.allclose(f["Y"], m["Y"]) and (f["T"] == m["T"]).all()
    return m, f


# {
#   "責務": {"show": "見出しと表を表示する"},
#   "引数": {"title": "見出し", "df": "表"},
#   "戻り値": []
# }
def show(title, df):
    print(f"\n### {title}")
    print(df.to_string(float_format=lambda v: f"{v:.3f}"))


# {
#   "責務": {"main": "1つの種別(cr/fx)の60分予測を分解して表示する"},
#   "引数": {},
#   "戻り値": []
# }
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["cr", "fx"])
    ap.add_argument("--folder", required=True)
    ap.add_argument("--method", default="logit_qt")
    ap.add_argument("--share", type=float, default=0.1)
    a = ap.parse_args()
    cost, h = COST[a.kind], 12
    m, f = load(a.folder, a.kind, h)
    Y, T, S, SG = m["Y"], m["T"], m["S"], f["SG"]
    s = m["s_" + a.method]
    print(
        f"## {a.kind} 先{h * 5}分 手法={a.method} 費用{cost}bp 上位{a.share:.0%}を取引(1本遅れ、直前30日の閾値)"
    )
    df = ED.trade_frame(s, Y, T, S, a.share, cost, h)
    print(
        f"取引{len(df)}件 正解率{df.win.mean():.4f} 総損益{df.gross.mean():+.2f}bp 費用後{df.net.mean():+.2f}bp 1件の損益の標準偏差{df.gross.std():.1f}bp"
    )
    daily = df.groupby("day")["net"].sum()
    print(
        "日の損益の窓別:",
        {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in ED.window_stats(daily).items()},
    )
    show("銘柄別", ED.slice_table(df, "sym"))
    show("日本時間の時刻別", ED.slice_table(df, "hour"))
    show("曜日別(0=月)", ED.slice_table(df, "dow"))
    # 荒さ: 行ごとの1本の変動の銘柄内三分位。取引の行に合わせる
    ok = np.isfinite(s)
    idx = np.where(ok)[0]
    idx = idx[np.argsort(T[idx], kind="stable")]
    from fx_trader.predict.selection import trailing_share_mask

    mk = np.zeros(len(s), dtype=bool)
    mk[idx] = trailing_share_mask(np.abs(s[idx]), T[idx], a.share)
    sel = np.where(mk)[0]
    vb = ED.vol_bucket(SG, S)
    qlab = pd.to_datetime(df["t"] // 1000, unit="s").dt.to_period("Q").astype(str)
    show("四半期別(標本数と安定性)", ED.slice_table(df, qlab.values))
    nday = df.groupby("day").size()
    dpnl = df.groupby("day")["net"].sum()
    show(
        "1日の取引数の四分位別(日の損益。当日の件数は事前に分からない。説明用)",
        dpnl.groupby(pd.qcut(nday, 4, duplicates="drop")).agg(
            日数="count", 平均=lambda x: x.mean(), 日勝率=lambda x: (x > 0).mean()
        ),
    )
    show("荒さ(1本の変動の銘柄内三分位)別", ED.slice_table(df, vb[sel]))
    move = np.abs(SG[sel]) * np.sqrt(h) * 1e4
    q = pd.qcut(move, 5, labels=["Q1小", "Q2", "Q3", "Q4", "Q5大"])
    t5 = ED.slice_table(df, np.asarray(q))
    t5["期待値幅bp"] = pd.Series(move).groupby(np.asarray(q)).mean()
    show("期待値幅(√h×1本の変動)の五分位別", t5)
    conf_dec, rho = ED.confidence_decile_table(s, Y, cost)
    show(f"自信の十分位(0最低〜9最高)。順位相関{rho:+.2f}", conf_dec)
    cal, slope, ece = ED.calibration_deciles(s, Y)
    show(f"較正の十分位(予測確率と実現率)。傾き{slope:.2f} ECE{ece:.4f}", cal)
    names = [str(x) for x in f["names"]]
    show(
        "特徴の寄与(四半期ごとの順位相関IC・符号の一致率・ロジット係数)",
        ED.feature_contrib(f["X"], Y, T, S, names),
    )
    meths = [
        k[2:]
        for k in m.files
        if k.startswith("s_")
        and k[2:]
        in ("reversal", "logit", "logit_qt", "meta", "ridge_sign_qt", "ridge_w", "ridge_sign", "ev")
    ]
    corr, aw, ind, n = ED.error_overlap({k: m["s_" + k] for k in meths}, Y)
    show(f"手法間の正誤の相関(n={n})。全手法が外す割合{aw:.4f}、独立なら{ind:.4f}", corr)
    print("\n### 取引割合と費用の感度(費用後の平均bp / 日勝率)")
    for share in (0.02, 0.05, 0.1, 0.2, 0.5):
        d = ED.trade_frame(s, Y, T, S, share, cost, h)
        dd = d.groupby("day")["net"].sum()
        row = [f"{share:.0%} n={len(d)} 総{d.gross.mean():+.2f}"]
        for c in (0.0, cost / 2, cost, cost * 1.5):
            x = d.gross - c
            dc = x.groupby(d.day).sum()
            row.append(f"費用{c:.1f}:{x.mean():+.2f}/{(dc > 0).mean():.3f}")
        print("  ".join(row))
    print("\n### 先の幅の違い(自信上位10%、同じ費用)")
    for hh in (12, 48):
        p = f"{a.folder}mr/mr_{a.kind}_{hh}_base.npz"
        if os.path.exists(p):
            z = np.load(p)
            if "s_" + a.method in z.files:
                d = ED.trade_frame(z["s_" + a.method], z["Y"], z["T"], z["S"], 0.1, cost, hh)
                dd = d.groupby("day")["net"].sum()
                print(
                    f"  h={hh * 5}分: n={len(d)} 正解{d.win.mean():.4f} 総{d.gross.mean():+.2f} 費用後{d.net.mean():+.2f} 日勝率{(dd > 0).mean():.3f} 日シャープ{dd.mean() / dd.std():+.3f}"
                )


if __name__ == "__main__":
    main()
