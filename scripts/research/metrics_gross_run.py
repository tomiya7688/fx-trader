"""先物の指標が3規則の費用の前の値を予想できるかを、事前に固定した二段の検定とお金の検定で測る(探索)。

設定: config/metrics_gross.toml。入力: 判断の取引表(disc3_forward_run.py の出力)と data/binance_metrics。
出力: 標準出力と results/discovery/metrics_gross.json。投資の助言ではありません。

使い方: python scripts/research/metrics_gross_run.py --disc <表...> --metrics E:/projects/fx_trader/data/binance_metrics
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
from disc3_canonical_rescore import DAY_MS, DELAY_MS, load  # noqa: E402
from disc3_forward_run import load_crowd  # noqa: E402
from disc3_margin_alloc import TABLE_COST_BP  # noqa: E402
from disc3_yen import HOLD_MIN, p99_concurrent  # noqa: E402
from judge_integrator_run import boot_means, evaluate  # noqa: E402

from fx_trader.analysis.inference_overfit import holm  # noqa: E402
from fx_trader.costs import canonical_net_bp, load_cost_model  # noqa: E402
from fx_trader.discovery.forward3 import trailing_z  # noqa: E402
from fx_trader.integration import metrics_features as mf  # noqa: E402


# {
#   "責務": {"stage_one_two": "特徴ごとに、発見の傾き(Holm)と確認の傾き(同じ符号の片側)の二段を調べる"},
#   "引数": {
#     "y": "費用の前のbp", "xs": "特徴の名前からdir*特徴の配列", "day": "日の番号",
#     "disc": "発見の期間の印", "conf": "確認の期間の印", "alpha": "有意水準"
#   },
#   "戻り値": ["特徴ごとの発見・確認の傾きと二段の合否の辞書"]
# }
def stage_one_two(y, xs: dict, day, disc, conf, alpha: float) -> dict:
    found, p_two = {}, []
    for name, x in xs.items():
        ok = np.isfinite(x)
        found[name] = mf.cluster_slope(y[disc & ok], x[disc & ok], day[disc & ok])
        p_two.append(found[name]["p"])
    adj = holm(np.array(p_two), alpha)["adj_p"]
    out = {}
    for i, (name, x) in enumerate(xs.items()):
        ok = np.isfinite(x)
        c = mf.cluster_slope(y[conf & ok], x[conf & ok], day[conf & ok])
        same = np.sign(c["slope"]) == np.sign(found[name]["slope"])
        p_one = c["p"] / 2 if same else 1 - c["p"] / 2
        out[name] = {
            "発見": {k: round(float(v), 4) for k, v in found[name].items()},
            "発見のHolm補正後p": round(float(adj[i]), 4),
            "確認": {k: round(float(v), 4) for k, v in c.items()},
            "確認の片側p(同じ符号のとき)": round(float(p_one), 4),
            "二段を通った": bool(adj[i] < alpha and same and p_one < alpha),
        }
    return out


# {
#   "責務": {"money_test": "発見のしきい値で選んだ部分を、確認の期間で円と複利と日のブートストラップで採点する"},
#   "引数": {"e": "確認の期間の判断の表", "use": "建てる印", "nets": "費用後のbp(中央値と75%点)", "k": "建玉の分母", "days": "確認の全暦日", "cfg": "設定", "n_tests": "Bonferroniの数"},
#   "戻り値": ["円の指標と下限の辞書"]
# }
def money_test(e, use, nets: dict, k: int, days, cfg: dict, n_tests: int) -> dict:
    lev = cfg["leverage"]
    res, daily = evaluate(e, use, nets["median"], k, lev, days)
    _, high = evaluate(e, use, nets["p75"], k, lev, days)
    level = 100 * (1 - cfg["test"]["alpha"] / n_tests)
    low = float(np.percentile(boot_means(daily, cfg["test"]), 100 - level))
    res["75%点の費用の合計円"] = round(float(high.sum()))
    res["日の円の平均の片側下限(Bonferroni)"] = round(low, 2)
    res["お金の検定を通った"] = bool(daily.sum() > 0 and low > 0 and high.sum() > 0)
    return res


# {
#   "責務": {"placebo_rate": "特徴の列を銘柄ごとに30日以上ずらして二段の検定を繰り返し、誤って通る割合を返す"},
#   "引数": {"tables": "銘柄ごとのfeature_table", "rows": "主の群の判断の表", "sym_idx": "銘柄ごとの行の位置", "cfg": "設定", "split_ms": "発見と確認の境(ms)"},
#   "戻り値": ["誤って通った割合と特徴ごとの回数の辞書"]
# }
def placebo_rate(tables: dict, rows: pd.DataFrame, sym_idx: dict, cfg: dict, split_ms: int) -> dict:
    test = cfg["test"]
    rng = np.random.default_rng(test["seed"])
    y, day = rows["gross"].to_numpy(), rows["day"].to_numpy()
    direction = rows["dir"].to_numpy(float)
    disc, conf = (rows["ts"] < split_ms).to_numpy(), (rows["ts"] >= split_ms).to_numpy()
    hits, any_hit = dict.fromkeys(mf.FEATURES, 0), 0
    lo, hi = test["placebo_min_lag_days"] * 24, test["placebo_max_lag_days"] * 24
    for _ in range(test["placebo_paths"]):
        xs = {name: np.full(len(rows), np.nan) for name in mf.FEATURES}
        for sym, idx in sym_idx.items():
            f = mf.features_at(
                mf.shift_table(tables[sym], int(rng.integers(lo, hi + 1))),
                rows["ts"].to_numpy()[idx],
            )
            for name in mf.FEATURES:
                xs[name][idx] = direction[idx] * f[name]
        out = stage_one_two(y, xs, day, disc, conf, test["alpha"])
        passed = [n for n, v in out.items() if v["二段を通った"]]
        any_hit += bool(passed)
        for n in passed:
            hits[n] += 1
    return {
        "誤って通った割合": round(any_hit / test["placebo_paths"], 4),
        "特徴ごとの回数": hits,
        "置き換えの数": test["placebo_paths"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--disc", type=Path, nargs="+", required=True)
    ap.add_argument("--metrics", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=Path("config/metrics_gross.toml"))
    ap.add_argument("--out", type=Path, default=Path("results/discovery/metrics_gross.json"))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = tomllib.loads(args.config.read_text(encoding="utf-8"))
    lev, test, feat = cfg["leverage"], cfg["test"], cfg["features"]
    ms = lambda s: pd.Timestamp(s, tz="UTC").value // 10**6  # noqa: E731
    start, split, cut = ms(cfg["start"]), ms(cfg["split"]), ms(cfg["before"])

    t = load(args.disc, cfg["delay"], start, cut)
    hold = (t["rule"].map(HOLD_MIN) * 60_000).to_numpy()
    t["gross"] = t["net"] + TABLE_COST_BP
    early = t["ts"].to_numpy() < split
    k, _ = p99_concurrent(t["ts"].to_numpy()[early], hold[early])
    notional = lev * cfg["capital_yen"] / k
    model = load_cost_model()
    nets = {}
    for q in ("median", "p75"):
        c = model.table(
            t["sym"].to_numpy(), t["ts"].to_numpy() + DELAY_MS, hold, notional, quantile=q
        )
        nets[q] = canonical_net_bp(t["net"], TABLE_COST_BP, c["total_bp"].to_numpy())
        if q == "median":
            t["cost"] = c["total_bp"].to_numpy()

    # 銘柄ごとの特徴の表と、判断の時刻の特徴
    tables, feats = {}, {name: np.full(len(t), np.nan) for name in mf.FEATURES}
    for sym in sorted(t["sym"].unique()):
        bs = mf.binance_symbol(sym)
        tables[sym] = mf.feature_table(
            mf.load_metrics(args.metrics / "metrics", bs, cut),
            mf.load_funding(args.metrics / "funding", bs, cut),
            feat,
        )
        idx = np.flatnonzero((t["sym"] == sym).to_numpy())
        got = mf.features_at(tables[sym], t["ts"].to_numpy()[idx])
        for name in mf.FEATURES:
            feats[name][idx] = got[name]
    res: dict = {
        "設定": cfg,
        "入力": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in args.disc},
        "件数": len(t),
        "建玉の分母(発見の期間の同時数)": k,
        "1件の円": round(notional),
        "欠けた特徴の件数": {n: int(np.isnan(v).sum()) for n, v in feats.items()},
        "群": {},
    }
    conf_days = np.arange(split // DAY_MS, (cut - 1) // DAY_MS + 1)
    for gname, rules in (("主", cfg["groups"]["primary"]), ("副", cfg["groups"]["secondary"])):
        g = t["rule"].isin(rules).to_numpy()
        rows = t[g].reset_index(drop=True)
        direction = rows["dir"].to_numpy(float)
        xs = {n: direction * feats[n][g] for n in mf.FEATURES}
        disc, conf = (rows["ts"] < split).to_numpy(), (rows["ts"] >= split).to_numpy()
        stage = stage_one_two(
            rows["gross"].to_numpy(), xs, rows["day"].to_numpy(), disc, conf, test["alpha"]
        )
        e = rows[conf].reset_index(drop=True)
        gnets = {q: nets[q][g][conf] for q in nets}
        all_use = np.ones(len(e), dtype=bool)
        out: dict = {
            "合否に使う": gname == "主",
            "判断の件数": {"発見": int(disc.sum()), "確認": int(conf.sum())},
            "確認の全部を建てる": money_test(e, all_use, gnets, k, conf_days, cfg, 1),
            "特徴": {},
        }
        for name, x in xs.items():
            sign = stage[name]["発見"]["slope"]
            use = mf.pick_extreme(x[conf], x[disc], test["top_quantile"], sign)
            sel = e[use]
            entry = stage[name] | {
                "上位の部分(確認)": money_test(e, use, gnets, k, conf_days, cfg, len(xs))
                if use.any()
                else None,
                "上位の部分の費用の前bp": round(float(sel["gross"].mean()), 2)
                if len(sel)
                else None,
                "上位の部分の費用bp": round(float(sel["cost"].mean()), 2) if len(sel) else None,
                "上位の部分の件数": int(use.sum()),
            }
            entry["予想できる"] = bool(
                gname == "主"
                and entry["二段を通った"]
                and entry["上位の部分(確認)"] is not None
                and entry["上位の部分(確認)"]["お金の検定を通った"]
            )
            out["特徴"][name] = entry
        if gname == "主":
            # 検定の較正: 置き換えで誤って通る割合
            sym_idx = {s: np.flatnonzero((rows["sym"] == s).to_numpy()) for s in tables}
            out["置き換え"] = placebo_rate(tables, rows, sym_idx, cfg, split)
            out["置き換えの較正を満たす"] = bool(
                out["置き換え"]["誤って通った割合"] <= test["placebo_max_false_rate"]
            )
            for n in out["特徴"]:
                out["特徴"][n]["予想できる"] &= out["置き換えの較正を満たす"]
            # 規則の入力(全体のロング/ショート比)との相関(同じ情報を言い直しただけでないか)
            corr = []
            for sym in tables:
                hourly = load_crowd(args.metrics / "metrics", mf.binance_symbol(sym))
                if hourly.empty or tables[sym].empty:
                    continue
                crowd = pd.Series(
                    trailing_z(hourly[hourly.index < cut].to_numpy(float)),
                    index=hourly[hourly.index < cut].index,
                )
                both = pd.concat([crowd.rename("c"), tables[sym]["top_trader_ls"]], axis=1).dropna()
                if len(both) > 100:
                    corr.append(float(both["c"].corr(both["top_trader_ls"])))
            out["上位トレーダー比と規則の入力zの相関(銘柄の平均)"] = round(float(np.mean(corr)), 3)
        res["群"][gname] = out
    res["主の群で予想できる特徴"] = [
        n for n, v in res["群"]["主"]["特徴"].items() if v["予想できる"]
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(res, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "予想できる特徴": res["主の群で予想できる特徴"],
                "置き換え": res["群"]["主"]["置き換え"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
