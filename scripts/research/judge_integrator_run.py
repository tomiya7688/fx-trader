"""判断単位の統合器を、3規則の判断の記録で歩進に測り、事前に固定した合否を出す(探索)。

設定: config/judge_integrator.toml。入力: 判断の取引表(disc3_forward_run.py の出力、1つ以上)。
出力: 標準出力と results/discovery/judge_integrator.json。投資の助言ではありません。

使い方: python scripts/research/judge_integrator_run.py --disc <disc3_trades_all.csv> <他の銘柄の表>
"""

import argparse
import hashlib
import json
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from disc3_canonical_rescore import DAY_MS, DELAY_MS, compound, load, walk_forward_mask  # noqa: E402
from disc3_margin_alloc import TABLE_COST_BP, allocate, metrics  # noqa: E402
from disc3_yen import HOLD_MIN, p99_concurrent  # noqa: E402

from fx_trader.analysis.inference_overfit import (  # noqa: E402
    dsr,
    hac_tstat,
    holm,
    moments,
    newey_west_variance,
    sharpe_ratio,
    stationary_bootstrap_indices,
)
from fx_trader.costs import canonical_net_bp, load_cost_model  # noqa: E402
from fx_trader.integration import judge_integrator as ji  # noqa: E402

MODELS = ("ridge", "gbm")


# {
#   "責務": {"boot_means": "定常ブートストラップの平均の列を作る"},
#   "引数": {"x": "日の値", "cfg": "judge の設定(block_days, paths, seed)"},
#   "戻り値": ["平均の列"]
# }
def boot_means(x: np.ndarray, cfg: dict) -> np.ndarray:
    rng = np.random.default_rng(cfg["seed"])
    idx = stationary_bootstrap_indices(len(x), cfg["block_days"], cfg["paths"], rng)
    return x[idx].mean(axis=1)


# {
#   "責務": {"evaluate": "建てる印の1版を、固定の建玉の円と複利と内訳で採点する"},
#   "引数": {
#     "t": "評価の期間の判断の表", "use": "建てる印", "net": "費用後のbp", "k": "建玉の分母の同時数",
#     "lev": "レバレッジ上限", "days": "評価の全暦日"
#   },
#   "戻り値": ["指標の辞書", "日の円の配列"]
# }
def evaluate(t: pd.DataFrame, use: np.ndarray, net: np.ndarray, k: int, lev: float, days):
    sel = t[use].assign(net=net[use])
    if len(sel):
        pnl, took = allocate(sel, lev, k, None, slip=False)
    else:
        pnl, took = np.zeros(0), np.zeros(0, dtype=bool)
    day = sel["day"].to_numpy()
    daily = pd.Series(pnl).groupby(day).sum().reindex(days, fill_value=0.0).to_numpy()
    out = {
        "判断の件数": int(use.sum()),
        "建てた件数": int(took.sum()),
        "合計円": round(float(daily.sum())),
        "年換算円": round(float(daily.mean() * 365)),
    }
    if took.any():
        g = sel[took]
        out |= {
            "費用の前bp": round(float(g["gross"].mean()), 2),
            "費用bp": round(float((g["gross"] - g["net"]).mean()), 2),
            "費用の後bp": round(float(g["net"].mean()), 2),
        }
        m = metrics(pnl, day, days)
        out |= {key: v for key, v in m.items() if key != "年換算円"}
        out["日の円のHACのt値"] = round(hac_tstat(daily)["t"], 2)
        out["複利"] = compound(daily)
    return out, daily


# {
#   "責務": {"by_group": "群と半年ごとに、費用の前の値と日でまとめた検定統計量を出す(結果の後の記述)"},
#   "引数": {"e": "評価の期間の判断の表(gross, cost, ts, day, sym)", "group": "行ごとの群の名前"},
#   "戻り値": ["群から、全期間と半年ごとの件数・銘柄の数・費用の前bp・費用bp・検定統計量への辞書"]
# }
def by_group(e: pd.DataFrame, group: np.ndarray) -> dict:
    half = ji.halfyear_starts(e["ts"])

    def row(g: pd.DataFrame) -> dict:
        day = g.groupby("day")["gross"].agg(["sum", "count"])
        mean = float(g["gross"].mean())
        # 日ごとの偏差の和のHACで、同じ日の判断のまとまりを考えた標準誤差にします
        dev = (day["sum"] - mean * day["count"]).to_numpy()
        se = np.sqrt(newey_west_variance(dev) / len(dev)) * len(dev) / len(g)
        return {
            "件数": len(g),
            "銘柄の数": int(g["sym"].nunique()),
            "費用の前bp": round(mean, 2),
            "費用の前の検定統計量": round(float(mean / se), 2),
            "費用bp": round(float(g["cost"].mean()), 2),
        }

    out = {}
    for name in sorted(set(group)):
        m = group == name
        out[str(name)] = {
            "全期間": row(e[m]),
            "半年": {
                str(pd.Timestamp(h, unit="ms").date()): row(e[m & (half == h)])
                for h in np.unique(half[m])
            },
        }
    return out


# {
#   "責務": {"judge": "事前に固定した6条件を版ごとに調べる"},
#   "引数": {
#     "daily": "版ごとの日の円(中央値の費用)", "high": "版ごとの日の円(75%点の費用)",
#     "days": "評価の全暦日", "cut_day": "データの終わりの日", "cfg": "judge の設定"
#   },
#   "戻り値": ["版ごとの条件の値と合否"]
# }
def judge(daily: dict, high: dict, days: np.ndarray, cut_day: int, cfg: dict) -> dict:
    # 試行の間のばらつきは、建てた版の全部(見送りは0固定なので除く)の日のシャープの分散です
    sharpes = {n: float(sharpe_ratio(x)) for n, x in daily.items() if x.std() > 0}
    var_sr = float(np.var(list(sharpes.values()), ddof=1))
    raw = []
    for name in MODELS:
        x = daily[name]
        b = boot_means(x, cfg)
        raw.append((1 + int((b - x.mean() >= x.mean()).sum())) / (1 + len(b)))
    adj = holm(raw, cfg["alpha"])
    adjusted = adj["adj_p"]
    out = {}
    for i, name in enumerate(MODELS):
        x = daily[name]
        d = x - daily["組の選別"]
        low, up = np.percentile(boot_means(d, cfg), [2.5, 97.5])
        deflated = (
            dsr(sharpes[name], cfg["trials"], var_sr, len(x), *moments(x))
            if name in sharpes
            else 0.0
        )
        recent = float(x[days > cut_day - cfg["recent_days"]].sum())
        checks = {
            "1 合計が正": bool(x.sum() > 0),
            "2 平均が0より大きい(Holm)": bool(x.sum() > 0 and adjusted[i] < cfg["alpha"]),
            "3 DSR": bool(deflated >= cfg["dsr_min"]),
            "4 組の選別より良い": bool(d.mean() > 0 and low > 0),
            "5 直近の窓が正": bool(recent > 0),
            "6 75%点の費用でも正": bool(high[name].sum() > 0),
        }
        out[name] = {
            "条件": checks,
            "合格": all(checks.values()),
            "確率(補正前)": round(raw[i], 4),
            "確率(Holm)": round(float(adjusted[i]), 4),
            "DSR": round(float(deflated), 4),
            "組の選別との日の差の平均円": round(float(d.mean()), 3),
            "差の95%区間": [round(float(low), 3), round(float(up), 3)],
            "直近365日の円": round(recent),
            "75%点の費用の合計円": round(float(high[name].sum())),
        }
    return out


# {
#   "責務": {"main": "読み込み、軸と学習、比較、合否、分解を出力する"},
#   "引数": [],
#   "戻り値": [],
#   "副作用": {"ファイル": "--out の結果を書く"}
# }
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--disc", type=Path, nargs="+", required=True)
    ap.add_argument("--config", type=Path, default=Path("config/judge_integrator.toml"))
    ap.add_argument("--out", type=Path, default=Path("results/discovery/judge_integrator.json"))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = tomllib.loads(args.config.read_text(encoding="utf-8"))
    walk, lev = cfg["walk"], cfg["leverage"]
    cut = pd.Timestamp(cfg["before"], tz="UTC").value // 10**6
    t = load(args.disc, cfg["delay"], 0, cut)
    t["end"] = t["ts"] + DELAY_MS + t["rule"].map(HOLD_MIN) * 60_000
    t["gross"] = t["net"] + TABLE_COST_BP

    starts = ji.halfyear_starts(t["ts"])
    first = next(
        int(e) for e in np.unique(starts) if (t["end"] < e).sum() >= walk["min_train_rows"]
    )
    past = t["ts"].to_numpy() < first
    hold = (t["rule"].map(HOLD_MIN) * 60_000).to_numpy()
    k, _ = p99_concurrent(t["ts"].to_numpy()[past], hold[past])
    notional = lev * cfg["capital_yen"] / k
    model = load_cost_model()
    nets, costs = {}, {}
    for q in ("median", "p75"):
        c = model.table(
            t["sym"].to_numpy(), t["ts"].to_numpy() + DELAY_MS, hold, notional, quantile=q
        )
        costs[q] = c["total_bp"].to_numpy()
        nets[q] = canonical_net_bp(t["net"], TABLE_COST_BP, costs[q])
    t["cost"] = costs["median"]

    axes = ji.axes_for(t, walk["axis_window"], walk["axis_min"])
    regime = (t["rule"] + "|" + t["荒さ"]).to_numpy()
    by_regime = ji.axes_table(
        regime, t["ts"], t["end"], t["gross"], nets["median"], walk["axis_window"], walk["axis_min"]
    )
    span = (t["ts"] >= first).to_numpy()
    uses = {
        "見送り": np.zeros(len(t), dtype=bool),
        "全部": np.ones(len(t), dtype=bool),
        "組の選別": walk_forward_mask(t, nets["median"])[0],
        "軸の配分": np.nan_to_num(by_regime["mean_net"], nan=-1.0) > 0,
    }
    preds = {}
    for suffix, ax in (("", axes), ("(軸なし)", None)):
        X = ji.design_matrix(t, ax)
        for kind in MODELS:
            params = dict(cfg["models"][kind])
            preds[kind + suffix] = ji.walk_forward_predict(
                X,
                t["gross"],
                t["ts"],
                t["end"],
                kind,
                params,
                walk["min_train_rows"],
                tuple(walk["winsor"]),
            )
            uses[kind + suffix] = ji.take(preds[kind + suffix], t["cost"], walk["threshold_bp"])

    cut_day = int((cut - 1) // DAY_MS)
    days = np.arange(first // DAY_MS, cut_day + 1)
    e = t[span].reset_index(drop=True)
    res: dict = {
        "設定": cfg,
        "入力": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in args.disc},
        "件数": len(t),
        "評価の始まり": str(pd.Timestamp(first, unit="ms").date()),
        "評価の件数": len(e),
        "評価の日数": len(days),
        "建玉の分母(過去の同時数)": k,
        "1件の円": round(notional),
        "版": {},
    }
    daily, high = {}, {}
    for name, use in uses.items():
        u = use[span]
        res["版"][name], daily[name] = evaluate(e, u, nets["median"][span], k, lev, days)
        _, high[name] = evaluate(e, u, nets["p75"][span], k, lev, days)
        res["版"][name]["75%点の費用の合計円"] = round(float(high[name].sum()))
        res["版"][name]["直近の窓の円"] = {
            str(w): round(float(daily[name][days > cut_day - w].sum())) for w in (730, 365, 180, 90)
        }
        half = (
            pd.Series(daily[name], index=ji.halfyear_starts(days * DAY_MS)).groupby(level=0).sum()
        )
        res["版"][name]["半年ごとの円"] = {
            str(pd.Timestamp(i, unit="ms").date()): round(float(v)) for i, v in half.items()
        }
        sel = e[u].assign(net=nets["median"][span][u])
        res["版"][name]["分解"] = {
            by: {
                str(key): {
                    "件数": len(g),
                    "費用の前bp": round(float(g["gross"].mean()), 2),
                    "費用bp": round(float((g["gross"] - g["net"]).mean()), 2),
                    "費用の後bp": round(float(g["net"].mean()), 2),
                }
                for key, g in sel.groupby(by)
            }
            for by in ("rule", "sym", "荒さ")
        }
    for name, pred in preds.items():
        p, g = pred[span], e["gross"].to_numpy()
        ok = np.isfinite(p)
        bins = pd.qcut(pd.Series(p[ok]).rank(method="first"), 10, labels=False)
        res["版"][name]["予想の10分位の実績"] = [
            {
                "予想の費用の前bp": round(float(p[ok][bins == i].mean()), 2),
                "実績の費用の前bp": round(float(g[ok][bins == i].mean()), 2),
                "費用bp": round(float(e["cost"].to_numpy()[ok][bins == i].mean()), 2),
            }
            for i in range(10)
        ]
        res["版"][name]["予想と実績の順位相関"] = round(
            float(pd.Series(p[ok]).corr(pd.Series(g[ok]), method="spearman")), 4
        )
    res["合否"] = judge(daily, high, days, cut_day, cfg["judge"])
    # ここから下は結果の後の分解で、合否に使いません
    parts = model.table(
        t["sym"].to_numpy(), t["ts"].to_numpy() + DELAY_MS, hold, notional, quantile="median"
    )
    no_spread = (t["gross"] - (t["cost"] - parts["spread_bp"].to_numpy())).to_numpy()
    band = np.select([e["cost"] <= 6, e["cost"] <= 15], ["6bp以下", "6から15bp"], "15bp超")
    res["費用の群ごとの費用の前の値"] = by_group(e, band)
    # 銘柄の顔ぶれを固定して時期を比べるため、1つ目の入力の表の銘柄とそれ以外に分けます
    first_syms = set(pd.read_csv(args.disc[0], usecols=["sym"])["sym"])
    source = np.where(e["sym"].isin(first_syms), "1つ目の表の銘柄", "他の銘柄")
    res["入力の表ごとの費用の前の値"] = by_group(e, source)
    res["全部の判断の費用の前の値"] = by_group(e, np.full(len(e), "全部"))
    # 規則 crowd240 の判断は途中の年から増えるので、顔ぶれを固定した比較は他の2規則で見ます
    two = np.where(e["rule"] == "disc_crowd240", "disc_crowd240", "spike60とbounce60")
    res["規則の群ごとの費用の前の値"] = by_group(e, two)
    res["規則ごと・半年ごとの判断の件数"] = (
        pd.crosstab(ji.halfyear_starts(e["ts"]), e["rule"])
        .rename(index=lambda h: str(pd.Timestamp(h, unit="ms").date()))
        .to_dict(orient="index")
    )
    res["軸の効き(軸ありと軸なしの日の円の差)"] = {}
    for name in MODELS:
        d = daily[name] - daily[name + "(軸なし)"]
        low, up = np.percentile(boot_means(d, cfg["judge"]), [2.5, 97.5])
        res["軸の効き(軸ありと軸なしの日の円の差)"][name] = {
            "平均円": round(float(d.mean()), 2),
            "95%区間": [round(float(low), 2), round(float(up), 2)],
            "直近365日の合計円": round(float(d[days > cut_day - 365].sum())),
        }
    res["価格差を払わない場合の上限"] = {}
    for name, use in uses.items():
        v, daily_ns = evaluate(e, use[span], no_spread[span], k, lev, days)
        res["価格差を払わない場合の上限"][name] = {
            key: v.get(key) for key in ("建てた件数", "年換算円", "費用の後bp", "日の円のHACのt値")
        } | {"直近365日の円": round(float(daily_ns[days > cut_day - 365].sum()))}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(res, ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8"
    )
    print("評価", res["評価の始まり"], "件", len(e), "日", len(days), "1件円", res["1件の円"])
    for name, v in res["版"].items():
        keys = (
            "建てた件数",
            "合計円",
            "年換算円",
            "費用の前bp",
            "費用bp",
            "費用の後bp",
            "日の円のHACのt値",
            "75%点の費用の合計円",
        )
        print(
            name,
            {key: v.get(key) for key in keys},
            v["直近の窓の円"],
            v.get("予想と実績の順位相関"),
        )
    for name, v in res["合否"].items():
        print(name, v)
    for key in (
        "全部の判断の費用の前の値",
        "入力の表ごとの費用の前の値",
        "費用の群ごとの費用の前の値",
    ):
        for name, v in res[key].items():
            print(name, v["全期間"])
            for h, r in v["半年"].items():
                print(" ", h, r)
    print(res["軸の効き(軸ありと軸なしの日の円の差)"])
    for name, v in res["価格差を払わない場合の上限"].items():
        print("上限", name, v)


if __name__ == "__main__":
    main()
