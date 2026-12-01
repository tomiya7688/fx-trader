# ruff: noqa: E501
# {
#   "責務": {"groups_integrate": "統合器の方式 pool を、新しいグループ軸(静的・地理・動的・重なる軸)の階層で動かし、日勝率・日シャープ・最悪の日の前後差を測る。流れの名前から銘柄を引き、分類を付ける"}
# }
# 使い方: PYTHONPATH=src nice -n 10 python scripts/research/groups_integrate.py 流れCSV 出力json
import json
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import groups_data as G  # noqa: E402

from fx_trader.groups import dynamic as D  # noqa: E402
from fx_trader.groups import features as GF  # noqa: E402
from fx_trader.groups import seasonality as SE  # noqa: E402
from fx_trader.groups.pooling import meta_from_taxonomy, symbol_of_stream  # noqa: E402
from fx_trader.groups.taxonomy import load_default  # noqa: E402
from fx_trader.integration.combiner import Policy, run_combiner  # noqa: E402
from fx_trader.integration.market_context import combine_context  # noqa: E402
from fx_trader.integration.metrics import daily_metrics  # noqa: E402
from fx_trader.integration.streams import build_book, load_streams, trading_day  # noqa: E402

TAX = load_default()


# {
#   "責務": {"daily_returns": "銘柄ごとの、取引日(日本時間7時境)の終値の対数収益を返す"}
# }
def daily_returns(days):
    """銘柄ごとの、取引日(日本時間7時境)の終値の対数収益。列 = 流れの銘柄名"""
    cols = {}
    for s in G.CRYPTO5 + G.FX6:
        c, _ = G.load5(s)
        d = trading_day(c.index.values)
        last = pd.Series(c.values, index=d).groupby(level=0).last()
        last = last.reindex(days).ffill(limit=5)
        cols[s] = np.log(last.values.astype(float))
    P = pd.DataFrame(cols)
    return P.diff().values, list(P.columns)


# {
#   "責務": {"dyn_labels": "暗号資産と円クロスを別々に、過去120日の窓で動的な群(クラスタ・ベータ・先行・変動)を求める"}
# }
def dyn_labels(days):
    R, syms = daily_returns(days)
    out = {}
    cr = [i for i, s in enumerate(syms) if s in G.CRYPTO5]
    fx = [i for i, s in enumerate(syms) if s in G.FX6]
    for kind, kw in (
        ("cluster", {"n_bands": 2}),
        ("beta", {"n_bands": 3}),
        ("lead", {"n_bands": 3}),
        ("vol", {"n_bands": 3}),
    ):
        lab = np.zeros((len(days), len(syms)), dtype=np.int64)
        for cols, off in ((cr, 10), (fx, 0)):
            Rs = R[:, cols]
            side = {"side": np.nan_to_num(np.nanmean(Rs, 1))} if kind == "beta" else {}
            kw2 = dict(kw)
            if kind == "cluster" and len(cols) > 4:
                kw2["n_bands"] = 3
            l = D.dynamic_labels(kind, Rs, window=120, every=5, **kw2, **side)
            lab[:, cols] = np.where(l > 0, l + off, 0)
        out[f"dyn_{kind}"] = lab
    return out, {s: i for i, s in enumerate(syms)}


# {
#   "責務": {"combo_axis": "クラスごとに違う軸(通貨は左、暗号資産は右)を、1つの軸にまとめる"}
# }
def combo_axis(names, per_class):
    """クラスごとに違う軸を、1つの軸にまとめる(通貨は左、暗号資産は右)"""
    out = []
    for n in names:
        s = symbol_of_stream(n, TAX)
        cls = TAX.primary(s, "asset_class") if s else None
        ax = per_class.get(cls)
        out.append((TAX.primary(s, ax) or "") if ax else "")
    return np.array(out, dtype=object)


VARIANTS = {
    "L0 従来(商品群←{手法,銘柄})": ([], ["asset_class", ["method", "symbol"]]),
    "S1 +経済圏/目的": (["purpose_econ"], ["asset_class", ["method", "symbol", "purpose_econ"]]),
    "S2 +地域/合意": (["region_cons"], ["asset_class", ["method", "symbol", "region_cons"]]),
    "S3 +金利水準/時価総額帯": (["rate_cap"], ["asset_class", ["method", "symbol", "rate_cap"]]),
    "S4 +地理(小地域)": (["geo_subregion"], ["asset_class", ["method", "symbol", "geo_subregion"]]),
    "S5 +地理(大陸)": (["geo_continent"], ["asset_class", ["method", "symbol", "geo_continent"]]),
    "S6 重なる3軸(兄弟)": (
        ["purpose_econ", "region_cons", "rate_cap"],
        ["asset_class", ["method", "symbol", "purpose_econ", "region_cons", "rate_cap"]],
    ),
    "S7 入れ子 商品群→経済圏/目的→{手法,銘柄}": (
        ["purpose_econ"],
        ["asset_class", "purpose_econ", ["method", "symbol"]],
    ),
    "S8 入れ子 商品群→大陸→小地域→{手法,銘柄}": (
        ["geo_continent", "geo_subregion"],
        ["asset_class", "geo_continent", "geo_subregion", ["method", "symbol"]],
    ),
    "D1 +動的クラスタ": ([], ["asset_class", ["method", "symbol", "dyn_cluster"]]),
    "D2 +動的ベータ帯": ([], ["asset_class", ["method", "symbol", "dyn_beta"]]),
    "D3 +動的先行/追随": ([], ["asset_class", ["method", "symbol", "dyn_lead"]]),
    "D4 +動的変動帯": ([], ["asset_class", ["method", "symbol", "dyn_vol"]]),
    "SD 静的+動的": (
        ["purpose_econ"],
        ["asset_class", ["method", "symbol", "purpose_econ", "dyn_cluster"]],
    ),
    "SD2 静的(経済圏)×動的クラスタの入れ子": (
        ["purpose_econ"],
        ["asset_class", "purpose_econ", "dyn_cluster", ["method", "symbol"]],
    ),
}


# {
#   "責務": {"evaluate": "統合の日損益から、全期間・前半・後半・直近の日勝率・日シャープ・最悪の日などを返す"}
# }
def evaluate(book, res_pnl, active):
    t = len(res_pnl)
    out = {}
    wins = {"all": slice(0, t), "h1": slice(0, t // 2), "h2": slice(t // 2, t)}
    # 暗号資産の流れがある期間(最初の暗号資産の流れの稼働日以降)
    for w in (90, 180, 365, 730):
        wins[f"r{w}"] = slice(max(0, t - w), t)
    for k, sl in wins.items():
        m = daily_metrics(res_pnl[sl], active[sl])
        out[k] = {x: m[x] for x in ("days", "win_rate", "win_low", "mean_bp", "sharpe", "worst_bp")}
    return out


# {
#   "責務": {"main": "構成(階層の順序)ごとに pool を動かし、参考の方式・場面(ctx)も測って、jsonへ保存する"}
# }
def main(path, outp):
    streams = load_streams(path)
    book0 = build_book(streams)
    days = book0.days
    names = list(book0.names)
    dyn, aidx = dyn_labels(days)
    pol = Policy(
        method="pool",
        lookback_days=90,
        warmup_days=30,
        min_sharpe=0.05,
        max_weight=0.6,
        group_cap=0.8,
        abstain_lookback=10,
    )
    results = {"n_streams": len(names), "days": int(len(days))}
    for label, (extra_axes, order) in VARIANTS.items():
        t0 = time.time()
        tax_axes = [
            a
            for a in ("asset_class", "geo_continent", "geo_subregion")
            if a in set(order_flat(order))
        ] or ["asset_class"]
        meta = meta_from_taxonomy(
            names,
            tax_axes,
            order,
            tax=TAX,
            dynamic=dyn,
            asset_index=aidx,
            method_fn=lambda n: n.rsplit(":", 1)[0],
        )
        ax = meta["axes"]
        ax["purpose_econ"] = combo_axis(names, {"fx": "ccy_economy", "crypto": "purpose"})
        ax["region_cons"] = combo_axis(names, {"fx": "ccy_region", "crypto": "consensus"})
        ax["rate_cap"] = combo_axis(names, {"fx": "ccy_rate_level", "crypto": "mcap_band"})
        book = type(book0)(**{**book0.__dict__, "meta": meta})
        res = run_combiner(book, pol)
        results[label] = evaluate(book, res.pnl, res.active)
        print(f"{label}: {time.time() - t0:.0f}s all={results[label]['all']}", flush=True)
        json.dump(results, open(outp, "w"), ensure_ascii=False, indent=1)
    # 参考: 他の方式(従来のメタ)
    meta0 = {"method": np.array([n.rsplit(":", 1)[0] for n in names]), "symbol": np.array([symbol_of_stream(n, TAX) for n in names]),
             "asset": np.array([TAX.primary(symbol_of_stream(n, TAX), "asset_class") for n in names])}  # fmt: skip
    book = type(book0)(**{**book0.__dict__, "meta": meta0})
    res = run_combiner(book, pol)
    results["L0b 従来のmeta(axes無し)"] = evaluate(book, res.pnl, res.active)
    for m in ("select", "ewma", "multi"):
        r = run_combiner(
            book,
            Policy(
                method=m,
                lookback_days=90,
                warmup_days=30,
                min_sharpe=0.05,
                max_weight=0.6,
                group_cap=0.8,
                abstain_lookback=10,
            ),
        )
        results[f"参考 {m}"] = evaluate(book, r.pnl, r.active)
    # 場面(context)として、季節・祝日・群の散らばりを渡す(方式ctx)。場面なし(定数)と比べる
    R, _ = daily_returns(days)
    hol, _, _ = SE.holiday_features(days, "us")
    heat = SE.season_flag(days, "heating")
    disp = np.nan_to_num(np.nanstd(R, axis=1))
    ctxs = {
        "C0 場面なし(定数)": np.ones(len(days), dtype=int),
        "C1 米の祝日の窓": (hol > 0).astype(int) + 1,
        "C2 北半球の暖房期": (heat > 0).astype(int) + 1,
        "C3 群の散らばり3段階": GF.causal_tercile(disp, window=250, min_periods=30) + 1,
        "C4 米祝日×暖房期": combine_context(
            [(hol > 0).astype(int), (heat > 0).astype(int)], [1, 1]
        ),
    }
    cpol = Policy(
        method="ctx",
        lookback_days=90,
        warmup_days=30,
        min_sharpe=0.05,
        max_weight=0.6,
        group_cap=0.8,
        abstain_lookback=10,
    )
    for label, c in ctxs.items():
        book = type(book0)(**{**book0.__dict__, "meta": meta0, "context": c})
        r = run_combiner(book, cpol)
        results[f"ctx {label}"] = evaluate(book, r.pnl, r.active)
        print(label, results[f"ctx {label}"]["all"], flush=True)
    json.dump(results, open(outp, "w"), ensure_ascii=False, indent=1)
    print("done")


# {
#   "責務": {"order_flat": "階層の順序から、軸の名前を平らに取り出す"}
# }
def order_flat(order):
    for lv in order:
        if isinstance(lv, str):
            yield lv
        else:
            yield from lv


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
