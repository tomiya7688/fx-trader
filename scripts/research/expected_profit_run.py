"""期待損益の層の測定(docs/features/expected-profit.md)。

流れ(results/streams)を、費用を入れた『期待損益』で重み付けし、層あり/なしを同じ日・同じ実現(費用後)で比べる。
未来は使わない。層の設定の四半期ごとの選び直し(前向き)も並べる。結果は results/expected_profit/ にJSONで保存し、表を標準出力へ出す。
使い方: nice -n 10 .venv/bin/python scripts/research/expected_profit_run.py [--only A|B|C]
"""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from fx_trader.integration.combiner import Policy, run_combiner
from fx_trader.integration.expected_profit import (
    FEE_ONEWAY_BP,
    SPREAD_BP,
    CostModel,
    attach_costs,
    plan_orders,
)
from fx_trader.integration.expected_profit_eval import (
    DEFAULT_YEN,
    compare_arms,
    default_grid,
    expected_profit_review,
    quarterly_refit,
    yen_metrics,
)
from fx_trader.integration.streams import Stream, build_book, load_streams

ROOT = Path(__file__).resolve().parents[2]
STREAMS = ROOT / "results" / "streams"
OUT = ROOT / "results" / "expected_profit"
FEE0 = "crypto_leadlag_multi_fee0.csv.gz"


_grid = default_grid


def prefixed(streams, prefix):
    return [replace(s, name=f"{prefix}|{s.name}", group=f"{prefix}|{s.group}") for s in streams]


def cut(streams, first_day):
    out = []
    for s in streams:
        m = s.days >= first_day
        if m.any():
            out.append(Stream(s.name, s.group, s.days[m], s.pnl_bp[m], s.trades[m]))
    return out


def table(title, res, keys=("全期間", "直近365日", "直近180日", "直近90日")):
    print(f"\n## {title}")
    print(
        "| 腕 | "
        + " | ".join(f"{k} 円合計 / 勝率(全日) / 下限" for k in keys)
        + " | 全期間シャープ/最悪日/最大DD(円) | 最小注文で見送り |"
    )
    print("|---|" + "---|" * (len(keys) + 2))
    for name, a in res["arms"].items():
        cells = []
        for k in keys:
            m = a["metrics"].get(k)
            cells.append(
                "-"
                if not m
                else f"{m['total_yen']:+,.0f} / {m['win_all'] * 100:.1f}% / {m['win_all_wilson_low'] * 100:.0f}%"
            )
        g = a["metrics"]["全期間"]
        tail = f"{g['sharpe']:.2f} / {g['worst_yen']:+,.0f} / {g['maxdd_yen']:,.0f}"
        print(f"| {name} | " + " | ".join(cells) + f" | {tail} | {a['skipped_min_order']} |")


def slim(res):
    return {"arms": res["arms"], "n_total": res["n_total"], "days": int(res["daymask"].sum())}


def run_book(label, gross, net, policy, out):
    t0 = time.time()
    res = compare_arms(gross, net, policy, DEFAULT_YEN, meta=True)
    table(f"{label}: 層あり/なし(同じ日・費用後の実現・予算{DEFAULT_YEN['budget']:,.0f}円)", res)
    out["compare"] = slim(res)
    out["_res"] = res
    print(f"(比較 {time.time() - t0:.0f}秒)")
    n_total = DEFAULT_YEN["frac"] * DEFAULT_YEN["lev"] * DEFAULT_YEN["budget"]
    ep = run_combiner(net, replace(policy, method="ep", ep_notional_jpy=n_total))
    rev = expected_profit_review(net, ep, policy, DEFAULT_YEN)
    out["review"] = rev
    pc, sc = rev.get("portfolio_calibration", {}), rev.get("stream_calibration", {})
    print(f"\n### {label}: 期待損益の較正(層あり:ep)")
    for nm, c in (("統合(日)", pc), ("流れ×日", sc)):
        if c.get("slope") is not None:
            print(
                f"- {nm}: n={c['n']} 傾き{c['slope']:.2f} 切片{c['intercept']:+.1f}bp 順位相関{c['spearman']:+.2f} 偏り(実現-予測){c['bias']:+.1f}bp 符号の的中{(c['sign_hit'] or 0) * 100:.0f}% 90%区間の被覆{c['interval90_coverage'] * 100:.0f}%"
            )
            print(
                "  十分位(予測→実現): "
                + " ".join(f"{d['pred_mean']:+.0f}→{d['real_mean']:+.0f}" for d in c["deciles"])
            )
    dq = rev.get("decision_quality", {})
    if dq:
        print(f"- 見送り(流れ×日): {dq['skip']} 建てた: {dq['taken']}")
        print(f"- 評価モードの見送り日: {dq['abstain_days']}")
        al = dq["allocation"]
        print(
            f"- 配分: 最適比との距離(全変動){al.get('mean_tv')} 効率{al.get('mean_efficiency')} 後悔(事後の最良の単体との差,bp合計){al.get('total_regret_vs_best_single_bp')}"
        )
    out["orders"] = plan_orders(
        net,
        replace(policy, method="ep", ep_notional_jpy=n_total),
        DEFAULT_YEN["budget"],
        DEFAULT_YEN["frac"],
        DEFAULT_YEN["lev"],
    )[:15]
    t0 = time.time()
    q = quarterly_refit(net, policy, _grid(), DEFAULT_YEN)
    print(f"\n### {label}: 四半期ごとの選び直し(前向き) 全期間(基準={_grid()[0]}との比較)")
    base_key = ",".join(f"{k}={v}" for k, v in _grid()[0].items())
    for nm, m in (
        ("四半期再学習(前向き)", q["metrics"]),
        ("固定の基準", q["per_config"][base_key]),
    ):
        print(
            f"- {nm}: "
            + " / ".join(
                f"{k} 円{v['total_yen']:+,.0f} 勝率{v['win_all'] * 100:.1f}%(下限{v['win_all_wilson_low'] * 100:.0f}%)"
                for k, v in nm_items(m)
            )
        )
    best = sorted(
        q["per_config"].items(),
        key=lambda kv: -kv[1]["全期間"]["total_yen"] if "全期間" in kv[1] else 0,
    )
    print(
        f"- 事後の最良の設定(後知恵・参考): {best[0][0]} 円{best[0][1]['全期間']['total_yen']:+,.0f}; 最悪: {best[-1][0]} 円{best[-1][1]['全期間']['total_yen']:+,.0f}"
    )
    out["refit"] = {"metrics": q["metrics"], "chosen": q["chosen"], "per_config": q["per_config"]}
    print(f"(再学習 {time.time() - t0:.0f}秒)")
    return res


def nm_items(m):
    return [(k, v) for k, v in m.items() if k in ("全期間", "直近365日", "直近180日", "直近90日")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--stream", default=FEE0, help="Aの流れのファイル名(results/streams内)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    policy = Policy(method="ep")
    fee0 = load_streams(STREAMS / (a.stream if a.only == "A" else FEE0))
    fee0_names = {s.name for s in fee0}
    results = {
        "cost": {
            "spread_bp": SPREAD_BP,
            "fee_oneway_bp": FEE_ONEWAY_BP,
            "slip_bp": CostModel().slip_bp,
        }
    }

    if a.only in ("", "A"):
        gross = build_book(fee0)
        # 遅れの実測: 同じ流れの遅れ1秒(l1)と遅れ3秒(l3)の平均損益の比
        names = list(gross.names)
        ratios = []
        for n in names:
            if "_l1_" in n:
                m = n.replace("_l1_", "_l3_")
                if m in names:
                    i, j = names.index(n), names.index(m)
                    ratios.append(gross.pnl[:, j].sum() / max(gross.pnl[:, i].sum(), 1e-9))
        results["delay_l3_over_l1"] = {"median": float(np.median(ratios)), "n": len(ratios)}
        print(
            f"遅れの実測: 遅れ3秒の粗利/遅れ1秒の粗利(中央値){np.median(ratios):.2f} ({len(ratios)}組)"
        )
        net = attach_costs(gross, CostModel())
        out = {}
        run_book(f"A[{a.stream}]: 先行遅行{len(fee0)}本", gross, net, policy, out)
        out.pop("_res", None)
        results["A"] = out
        sens = {}
        for label, cm in (
            ("費用1.0倍(基準)", CostModel()),
            ("費用1.5倍", CostModel(scale=1.5)),
            ("費用2倍", CostModel(scale=2.0)),
            ("遅れで粗利25%減", CostModel(delay_haircut=0.25)),
            ("遅れで粗利50%減+費用1.5倍", CostModel(delay_haircut=0.5, scale=1.5)),
            ("スプレッドも別に引く(全額)", CostModel(spread_included=False)),
        ):
            n2 = attach_costs(gross, cm)
            r = compare_arms(gross, n2, policy, DEFAULT_YEN, meta=False)
            sens[label] = {
                k: r["arms"][k]["metrics"]["全期間"]
                for k in (
                    "層あり:ep(最小注文の配り直しあり)",
                    "層なし・費用を見ない:adaptive",
                    "層なし・費用を見ない+配り直し:adaptive",
                    "等配分(費用後)+配り直し",
                    "単体上位(歩進)",
                )
            }
            print(
                f"\n感度[{label}]: "
                + " | ".join(
                    f"{k.split(':')[-1][:14]} 円{v['total_yen']:+,.0f} 勝率{v['win_all'] * 100:.1f}%"
                    for k, v in sens[label].items()
                )
            )
        results["A_sensitivity"] = sens

    if a.only in ("", "B"):
        first = 19600
        pieces = list(cut(fee0, first))
        gross_parts = pieces[:]
        for f in sorted(STREAMS.iterdir()):
            if f.name == FEE0 or not f.name.endswith((".csv", ".csv.gz")):
                continue
            gross_parts += prefixed(cut(load_streams(f), first), f.name.split(".")[0])
        gross = build_book(gross_parts)
        net = attach_costs(gross, CostModel(), names=fee0_names)
        print(f"\nB: 全部の流れ {len(gross.names)}本 日{len(gross.days)}")
        out = {}
        run_book(f"B: 全流れ{len(gross.names)}本(弱い流れも全部渡す)", gross, net, policy, out)
        # 先行遅行(手数料0)の期間(20240〜20634)だけで、流れを足した時の成績を、Aと同じ日で比べる
        res = out.pop("_res")
        rng = (net.days >= 20240) & (net.days <= 20634)
        out["B_on_A_days"] = {}
        print("\n### B(全流れ)を、先行遅行の期間(A)の日だけで測る(流れを足して下がらないか)")
        for name, yen in res["yen"].items():
            m = res["daymask"] & rng
            met = yen_metrics(yen, net.days, m, (yen != 0) & m, DEFAULT_YEN["budget"]).get("全期間")
            if met:
                out["B_on_A_days"][name] = met
                print(
                    f"- {name}: 円{met['total_yen']:+,.0f} 勝率{met['win_all'] * 100:.1f}%(下限{met['win_all_wilson_low'] * 100:.0f}%) シャープ{met['sharpe']:.2f} 最悪{met['worst_yen']:+,.0f}"
                )
        results["B"] = out

    if a.only in ("", "C"):
        results["C"] = {}
        for f in sorted(STREAMS.iterdir()):
            if f.name == FEE0 or not f.name.endswith((".csv", ".csv.gz")):
                continue
            st = load_streams(f)
            if len(st) < 2:
                continue
            gross = build_book(st)
            net = attach_costs(gross, CostModel(), names=set())
            r = compare_arms(
                gross, net, policy, {**DEFAULT_YEN, "budget": 10_000_000.0}, meta=False
            )
            keys = (
                "層あり:ep(配り直しなし)",
                "費用後の履歴・既存方式:adaptive",
                "費用後の履歴・既存方式:ewma",
                "等配分(費用後)",
                "単体上位(歩進)",
            )
            results["C"][f.name] = {k: r["arms"][k]["metrics"].get("全期間") for k in keys}
            print(
                f"\nC {f.name} ({len(st)}本): "
                + " | ".join(
                    f"{k.split(':')[-1][:12]} 円{(v or {}).get('total_yen', 0):+,.0f} 勝率{(v or {}).get('win_all', 0) * 100:.1f}%"
                    for k, v in results["C"][f.name].items()
                )
            )
    if a.only in ("", "T"):
        import pandas as pd

        from fx_trader.integration.expected_profit_eval import trade_level_study
        from fx_trader.integration.sizing import GRID_JPY, interp_slip_bp

        tr = pd.read_csv(ROOT / "results" / "trades" / "leadlag_leverage_2025-06_08_strength.csv")
        im = pd.read_csv(ROOT / "results" / "sizing" / "leadlag_impact_per_trade.csv.gz")
        # 同じ取引(銘柄・遅れ・時刻)で、実測の滑りの表を結ぶ
        tr = tr.merge(
            im.drop(columns=["pnl_bp", "z", "buy", "entry_px"]),
            on=["sym", "lag", "ts_s"],
            how="inner",
        )
        im = tr
        cols = [f"slip_w1_{g}" for g in GRID_JPY]
        results["T"] = {}
        for n_jpy in (30_000.0, 100_000.0, 1_000_000.0):
            sl = np.array([interp_slip_bp([n_jpy], r)[0] for r in im[cols].to_numpy()])
            st = trade_level_study(tr, sl, notional_jpy=n_jpy)
            results["T"][f"{n_jpy:.0f}"] = st
            c = st["calibration"]
            print(
                f"\nT 取引単位(建玉{n_jpy:,.0f}円): 予想のある取引{st['n_forecast']}/{st['n_trades']} 純の実現平均{st['mean_net_all_bp']:+.2f}bp"
            )
            if c.get("slope") is not None:
                print(
                    f"  較正: 傾き{c['slope']:.2f} 順位相関{c['spearman']:+.2f} 偏り{c['bias']:+.2f}bp 十分位(予測→実現) "
                    + " ".join(f"{d['pred_mean']:+.1f}→{d['real_mean']:+.1f}" for d in c["deciles"])
                )
            print(f"  見送り{st['skip']} / 建てた{st['taken']}")
            print(f"  層あり{st['layer']} / 全部建てる{st['always_trade']}")
    if a.only in ("", "S"):
        import pandas as pd

        from fx_trader.integration.expected_profit_eval import stack_study
        from fx_trader.integration.sizing import GRID_JPY, interp_slip_bp

        tr = pd.read_csv(ROOT / "results" / "trades" / "leadlag_leverage_2025-06_08_strength.csv")
        im = pd.read_csv(ROOT / "results" / "sizing" / "leadlag_impact_per_trade.csv.gz")
        tr = tr.merge(
            im.drop(columns=["pnl_bp", "z", "entry_px"]), on=["sym", "lag", "ts_s"], how="inner"
        )
        cols = [f"slip_w1_{g}" for g in GRID_JPY]
        results["S"] = {}
        for n_jpy in (30_000.0, 100_000.0, 1_000_000.0):
            t = tr.copy()
            t["slip"] = [interp_slip_bp([n_jpy], r)[0] for r in t[cols].to_numpy()]
            t["method"] = "lag" + t["lag"].astype(str)
            t["side"] = np.where(t["buy"] == 1, 1.0, -1.0)
            r = stack_study(t, ["lag1", "lag3"], notional_jpy=n_jpy)
            results["S"][f"{n_jpy:.0f}"] = r
            print(
                f"\nS 評価の合成(建玉{n_jpy:,.0f}円): 出来事{r['n_events']} 予想あり{r['n_forecast']}"
            )
            for k, v in r["arms"].items():
                print(
                    f"  {k}: 円{v['total_yen']:+,.0f} 日勝率{v['win_all'] * 100:.1f}%(下限{v['win_low'] * 100:.0f}%) {v['days']}日 最悪{v['worst_yen']:+,.0f} シャープ{v['sharpe']:.2f}"
                )
            st = r["stack"]
            for nm in ("calibration_before", "calibration"):
                c = st[nm]
                if c.get("slope") is not None:
                    print(
                        f"  期待損益の較正[{'前' if nm.endswith('before') else '後'}]: 傾き{c['slope']:.2f} 順位相関{c['spearman']:+.2f} 偏り{c['bias']:+.2f}bp 十分位(予測→実現) "
                        + " ".join(
                            f"{d['pred_mean']:+.1f}→{d['real_mean']:+.1f}" for d in c["deciles"]
                        )
                    )
            for nm in ("win_prob_uncalibrated_input", "win_prob"):
                w = st[nm]
                if "before" in w:
                    print(
                        f"  勝つ確率[{nm}]: 較正前 Brier{w['before']['brier']:.4f} ECE{w['before']['ece']:.4f} 最大乖離{w['before']['max_gap']:.3f} → 後 Brier{w['after']['brier']:.4f} ECE{w['after']['ece']:.4f} 最大乖離{w['after']['max_gap']:.3f} 合格{w['passed']}"
                    )
                    print(
                        "    後の十分位(予測→実現): "
                        + " ".join(
                            f"{d['pred']:.2f}→{d['real']:.2f}" for d in w["after"]["deciles"]
                        )
                    )
            print(
                f"  内訳: 割れ{st['split_events']} 見送り{st['skip_n']}(実現平均{st['skip_mean_real_bp']}) 建てた{st['taken_n']}(実現平均{st['taken_mean_real_bp']})"
            )
    (
        OUT
        / f"result_{a.only or 'all'}{'_' + a.stream.split('.')[0] if a.only == 'A' else ''}.json"
    ).write_text(
        json.dumps(
            results,
            ensure_ascii=False,
            indent=1,
            default=lambda o: o.item() if hasattr(o, "item") else str(o),
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
