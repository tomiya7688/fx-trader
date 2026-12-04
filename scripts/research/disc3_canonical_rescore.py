"""3規則(spike60・bounce60・crowd240)を、費用の正本(fx_trader.costs)で測り直し、負けを分解する。

入力: R16と同じ2つの取引表(遅れ5分、--before より前)と、前向きの取引表(--forward)。
建玉: R16と同じ固定の円(レバレッジ上限×元手÷最大の同時数)。複利の版は、同じ割合を元手に掛ける。
最初に、旧の固定の価格差を置いた模型で、R16の年+13,115円と、価格差版の年+551円を再現できることを確かめる。
分解: 費用の内訳、規則ごと、銘柄ごと。次の手: 過去の費用後の平均が正の(規則,銘柄)だけを半年ごとに選ぶ
(選ぶ時点より後の値は使わない)。価格差の小さい銘柄だけの版は、結果を見た後に決めたので探索です。
入りは判断の時刻の5分後(遅れ5分)で、費用の時刻にはこの値を使います。
前向きの取引は、入りと出の時刻の実際の気配の価格差とも比べます(--book)。
出力: 標準出力と results/discovery/disc3_canonical.json。投資の助言ではありません。
"""

import argparse
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from disc3_margin_alloc import SPREAD_BP, TABLE_COST_BP, allocate, metrics  # noqa: E402
from disc3_yen import CAPITAL, HOLD_MIN, p99_concurrent, stationary_paths  # noqa: E402

from fx_trader.analysis.inference_overfit import hac_tstat  # noqa: E402
from fx_trader.costs import CostModel, canonical_net_bp, load_cost_model  # noqa: E402

DAY_MS = 86_400_000
# 取引表の ts は判断の区切りの終わり。遅れ5分の版の入りはその5分後
DELAY_MS = 300_000
# 半年ごとの選び方に必要な、過去の件数
MIN_PAST = 200
# 呼値が1円で価格が約100円台のため、今の価格差の割合が大きい銘柄
COARSE_TICK = ("DOT", "ATOM")


# {
#   "責務": {"constant_model": "旧の研究が使った固定の価格差(時刻に依らない)の模型を作る。再現の確認用"},
#   "引数": {"base": "今の費用の模型"},
#   "戻り値": ["手数料は同じで、価格差が固定、滑りと持ち越しが0の模型"]
# }
def constant_model(base: CostModel) -> CostModel:
    flat = {s: np.full(24, v) for s, v in SPREAD_BP.items()}
    return CostModel(
        fee_oneway_bp=base.fee_oneway_bp,
        spread_bp={"median": flat, "p75": flat},
        slip_notional=base.slip_notional,
        slip_curves={base.slip_fallback: np.zeros(len(base.slip_notional))},
        slip_fallback=base.slip_fallback,
        carry_rate=0.0,
        carry_hour_jst=base.carry_hour_jst,
    )


# {
#   "責務": {"compound": "日の円を元手に対する日の割合にして、複利の年率と1年後の分布を返す"},
#   "処理": ["日末の割合を掛け合わせる", "定常ブートストラップの365日の道で、1年後の元手の中央値・5%点と半分以下の確率を出す"],
#   "引数": {"daily": "全暦日の日の円(固定の建玉、元手10万円)"},
#   "戻り値": ["指標の辞書"]
# }
def compound(daily: np.ndarray) -> dict:
    r = daily / CAPITAL
    log = np.log1p(np.maximum(r, -0.999999))
    equity = np.exp(np.cumsum(log))
    paths = np.exp(stationary_paths(log, 2000, 10, seed=7))
    return {
        "年率": round(float(np.exp(log.mean() * 365) - 1), 4),
        "最大の落ち込み率": round(
            float(np.max(1 - equity / np.maximum.accumulate(np.maximum(equity, 1)))), 4
        ),
        "最悪日率": round(float(r.min()), 4),
        "1年後の中央値円": round(float(np.median(paths[:, -1]) * CAPITAL)),
        "1年後の5%点円": round(float(np.percentile(paths[:, -1], 5) * CAPITAL)),
        "途中で半分以下の確率": float((paths.min(axis=1) <= 0.5).mean()),
    }


# {
#   "責務": {"score": "費用後のbpの列を、固定の建玉の円と複利で採点する"},
#   "引数": {"t": "時刻順の取引表", "net": "費用後のbp", "notional": "1取引の建玉(円)", "lev": "レバレッジ上限", "days": "全暦日"},
#   "戻り値": ["指標の辞書。日の円の平均のHACのt値を含む"]
# }
def score(t: pd.DataFrame, net: np.ndarray, notional: float, lev: float, days: np.ndarray) -> dict:
    tc = t.assign(net=net)
    pnl, _ = allocate(tc, lev, 1, notional, slip=False)
    day = tc["day"].to_numpy()
    daily = pd.Series(pnl).groupby(day).sum().reindex(days, fill_value=0.0).to_numpy()
    return {
        "件数": len(t),
        "1取引の平均bp": round(float(np.mean(net)), 3) if len(t) else 0.0,
        **metrics(pnl, day, days),
        "日の円のHACのt値": round(hac_tstat(daily)["t"], 2),
        "複利": compound(daily),
    }


# {
#   "責務": {"walk_forward_mask": "半年ごとに、それより前の費用後の平均が正の(規則,銘柄)の取引だけを選ぶ印を返す"},
#   "処理": [
#     "暦の半年に区切る",
#     "区切りの開始より前に決済した取引だけで、組ごとの件数と平均を出す",
#     "件数が足り、平均が正の組を、その半年に使う"
#   ],
#   "引数": {"t": "取引表(ts, rule, sym)", "net": "費用後のbp", "min_past": "必要な過去の件数"},
#   "戻り値": ["使う取引の印", "評価の始まり(最初に判定できる半年の開始のms)。判定できなければNone"]
# }
def walk_forward_mask(t: pd.DataFrame, net: np.ndarray, min_past: int = MIN_PAST):
    ts = t["ts"].to_numpy()
    end = ts + t["rule"].map(HOLD_MIN).to_numpy() * 60_000
    when = pd.to_datetime(ts, unit="ms")
    start = (
        pd.to_datetime({"year": when.year, "month": np.where(when.month <= 6, 1, 7), "day": 1})
        .to_numpy()
        .astype("datetime64[ms]")
        .astype(np.int64)
    )
    key = (t["rule"] + "|" + t["sym"]).to_numpy()
    use = np.zeros(len(t), dtype=bool)
    first = None
    for edge in np.unique(start):
        past = end < edge
        stats = pd.Series(net[past]).groupby(key[past]).agg(["count", "mean"])
        if not (stats["count"] >= min_past).any():
            continue
        first = int(edge) if first is None else first
        good = set(stats[(stats["count"] >= min_past) & (stats["mean"] > 0)].index)
        now = start == edge
        use[now] = np.isin(key[now], list(good))
    return use, first


# {
#   "責務": {"breakdown": "組ごとの件数、費用の前、費用、費用の後、年の円を返す"},
#   "引数": {"t": "取引表(grossとcost列を持つ)", "by": "分ける列", "notional": "1取引の円", "n_days": "全暦日の数"},
#   "戻り値": ["組ごとの辞書"]
# }
def breakdown(t: pd.DataFrame, by: str, notional: float, n_days: int) -> dict:
    out = {}
    for name, g in t.groupby(by):
        net = g["gross"] - g["cost"]
        out[str(name)] = {
            "件数": len(g),
            "費用の前bp": round(float(g["gross"].mean()), 2),
            "費用bp": round(float(g["cost"].mean()), 2),
            "費用の後bp": round(float(net.mean()), 2),
            "年換算円": round(float(net.sum() * notional / 1e4 / n_days * 365)),
        }
    return out


# {
#   "責務": {"observed_spread": "取引の入りと出の時刻の直後の気配から、実際の価格差(bp)の平均を返す"},
#   "処理": ["入りと出のそれぞれで、時刻以後60秒内の最初の気配を読む", "2つの価格差の平均を往復の値にする"],
#   "引数": {"db": "気配の記録", "symbols": "銘柄の列", "entry_ms": "入りの時刻", "exit_ms": "出の時刻"},
#   "戻り値": ["価格差(bp)の配列。どちらかの気配がなければNaN"]
# }
def observed_spread(db: Path, symbols, entry_ms, exit_ms) -> np.ndarray:
    con = sqlite3.connect(f"file:{db.resolve().as_posix()}?mode=ro", uri=True)
    query = (
        "select (ask-bid)/((ask+bid)/2)*1e4 from book_rows where source='gmo_crypto'"
        " and symbol=? and ts_ms>=? and ts_ms<? and bid>0 and ask>bid order by ts_ms limit 1"
    )
    out = []
    for symbol, a, b in zip(symbols, entry_ms, exit_ms, strict=True):
        found = [
            con.execute(query, (f"{symbol}_JPY", int(x), int(x) + 60_000)).fetchone()
            for x in (a, b)
        ]
        out.append((found[0][0] + found[1][0]) / 2 if all(found) else np.nan)
    con.close()
    return np.array(out)


# {
#   "責務": {"load": "取引表を読み、遅れと期間で絞り、時刻・規則・銘柄の順にする"},
#   "引数": {"paths": "CSVの一覧", "delay": "遅れの区分", "after": "以後(ms)", "before": "より前(ms)"},
#   "戻り値": ["取引表"]
# }
def load(paths: list[Path], delay: str, after: int, before: int) -> pd.DataFrame:
    t = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    t = t[(t["delay"] == delay) & (t["ts"] >= after) & (t["ts"] < before)]
    return t.sort_values(["ts", "rule", "sym"], kind="stable").reset_index(drop=True)


# {
#   "責務": {"main": "再現の確認、正本の費用の再採点、分解、次の手、前向きの再採点を出力する"},
#   "エラー": ["旧の値を再現できない時(AssertionError)"],
#   "引数": [],
#   "戻り値": [],
#   "副作用": {"ファイル": "--out の結果を書く"}
# }
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--disc", type=Path, default=Path("results/discovery/disc3_trades_all.csv"))
    ap.add_argument(
        "--oos", type=Path, default=Path("E:/program_files/soft/claude/tmp/disc3_oos_trades.csv")
    )
    ap.add_argument("--forward", type=Path, default=Path("results/discovery/disc3_trades.csv"))
    ap.add_argument("--forward-start", default="2026-12-02")
    ap.add_argument("--book", type=Path, default=Path("data/book.sqlite3"))
    ap.add_argument("--delay", default="5分")
    ap.add_argument("--before", default="2026-11-01")
    ap.add_argument("--lev", type=float, default=2.0)
    ap.add_argument("--out", type=Path, default=Path("results/discovery/disc3_canonical.json"))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cut = pd.Timestamp(args.before, tz="UTC").value // 10**6
    t = load([args.disc, args.oos], args.delay, 0, cut)
    days = np.arange(t["day"].min(), t["day"].max() + 1)
    hold = (t["rule"].map(HOLD_MIN) * 60_000).to_numpy()
    _, most = p99_concurrent(t["ts"].to_numpy(), hold)
    notional = args.lev * CAPITAL / most
    model = load_cost_model()
    entry = t["ts"].to_numpy() + DELAY_MS
    sym = t["sym"].to_numpy()
    gross = t["net"].to_numpy() + TABLE_COST_BP
    res: dict = {"件数": len(t), "日数": len(days), "1取引円": round(notional, 1)}

    # 再現の確認: 表の仮定と、旧の固定の価格差の版
    table = score(t, t["net"].to_numpy(), notional, args.lev, days)
    old = constant_model(model).table(sym, entry, hold, notional)
    old_net = canonical_net_bp(t["net"], TABLE_COST_BP, old["total_bp"])
    old_score = score(t, old_net, notional, args.lev, days)
    print("表の仮定(R16)", table["年換算円"], " 旧の固定の価格差", old_score["年換算円"])
    if abs(table["年換算円"] - 13115) > 1 or abs(old_score["年換算円"] - 551) > 1:
        raise AssertionError("旧の値を再現できない")
    res["再現"] = {"表の仮定(往復2bp)": table, "旧の固定の価格差+手数料": old_score}

    versions = {}
    parts = {}
    for name, quantile in (("正本(中央値)", "median"), ("正本(75%点)", "p75")):
        c = model.table(sym, entry, hold, notional, quantile=quantile)
        net = canonical_net_bp(t["net"], TABLE_COST_BP, c["total_bp"])
        versions[name] = score(t, net, notional, args.lev, days)
        parts[name] = c
        print(
            name, {k: versions[name][k] for k in ("1取引の平均bp", "年換算円", "日の円のHACのt値")}
        )
        print("  ", versions[name]["複利"])
    c = parts["正本(中央値)"]
    net = canonical_net_bp(t["net"], TABLE_COST_BP, c["total_bp"])
    res["再採点"] = versions
    res["費用の内訳bp(中央値の版の平均)"] = {
        k: round(float(c[k].mean()), 3)
        for k in ("fee_bp", "spread_bp", "slip_bp", "carry_bp", "total_bp")
    }
    res["仮定の印の割合"] = {
        k: round(float(c[k].mean()), 4)
        for k in ("fee_assumed", "spread_assumed", "slip_assumed", "carry_assumed")
    }
    print("費用の内訳", res["費用の内訳bp(中央値の版の平均)"], res["仮定の印の割合"])
    d = t.assign(
        gross=gross, cost=c["total_bp"].to_numpy(), year=pd.to_datetime(t["ts"], unit="ms").dt.year
    )
    for by, label in (("rule", "規則ごと"), ("sym", "銘柄ごと"), ("year", "年ごと")):
        res[label] = breakdown(d, by, notional, len(days))
        print(f"\n== {label}")
        for k, v in res[label].items():
            print(" ", k, v)

    # 呼値の粗い2銘柄(今の価格差を過去へ当てると重い)を除いた規則ごとの内訳
    fine = ~d["sym"].isin(COARSE_TICK)
    res["規則ごと(DOTとATOMを除く)"] = breakdown(d[fine], "rule", notional, len(days))
    res["合計の年換算円(DOTとATOMを除く)"] = round(
        float(((d["gross"] - d["cost"])[fine]).sum() * notional / 1e4 / len(days) * 365)
    )
    print("== DOTとATOMを除く", res["合計の年換算円(DOTとATOMを除く)"])
    for k, v in res["規則ごと(DOTとATOMを除く)"].items():
        print(" ", k, v)
    res["除いた版の採点"] = score(
        t[fine.to_numpy()], net[fine.to_numpy()], notional, args.lev, days
    )
    print(" ", res["除いた版の採点"])

    # 除いた版の規則ごとの検定値と、価格差が75%点の版(中央値の版が甘い分の確認)
    high = canonical_net_bp(t["net"], TABLE_COST_BP, parts["正本(75%点)"]["total_bp"])
    res["規則ごとの採点(DOTとATOMを除く)"] = {}
    for rule in sorted(t["rule"].unique()):
        m = (fine & (d["rule"] == rule)).to_numpy()
        mid = score(t[m], net[m], notional, args.lev, days)
        worse = score(t[m], high[m], notional, args.lev, days)
        row = {
            "中央値の版": {k: mid[k] for k in ("1取引の平均bp", "年換算円", "日の円のHACのt値")},
            "75%点の版": {k: worse[k] for k in ("1取引の平均bp", "年換算円", "日の円のHACのt値")},
        }
        res["規則ごとの採点(DOTとATOMを除く)"][rule] = row
        print(" ", rule, row)

    # 次の手1(未来を使わない): 半年ごとに、過去が正の組だけ
    use, first = walk_forward_mask(t, net)
    later = days[days >= first // DAY_MS]
    span = (t["ts"] >= first).to_numpy()
    wf = score(t[use & span], net[use & span], notional, args.lev, later)
    every = score(t[span], net[span], notional, args.lev, later)
    recent = days[days >= (cut // DAY_MS - 365)]
    last = (t["ts"] >= recent[0] * DAY_MS).to_numpy()
    res["次の手: 過去が正の組だけ(半年ごと)"] = {
        "評価の始まり": str(pd.Timestamp(first, unit="ms").date()),
        "選んだ版": wf,
        "全部の版(同じ期間)": every,
        "直近365日の選んだ版": score(t[use & last], net[use & last], notional, args.lev, recent),
    }
    print("\n== 過去が正の組だけ", wf)
    print("== 同じ期間の全部", every)
    print(
        "== 直近365日の選んだ版", res["次の手: 過去が正の組だけ(半年ごと)"]["直近365日の選んだ版"]
    )

    # 探索(結果を見た後に決めた絞り込み): 価格差と手数料の小さい銘柄
    cheap = np.isin(sym, ["BTC", "ETH", "XRP", "DOGE", "SOL"])
    res["探索: 価格差の小さい5銘柄"] = score(t[cheap], net[cheap], notional, args.lev, days)
    print("== 探索: 価格差の小さい5銘柄", res["探索: 価格差の小さい5銘柄"])

    start = pd.Timestamp(args.forward_start, tz="UTC").value // 10**6
    f = load([args.forward], args.delay, start, 2**62)
    if len(f):
        fh = (f["rule"].map(HOLD_MIN) * 60_000).to_numpy()
        fe = f["ts"].to_numpy() + DELAY_MS
        fc = model.table(f["sym"].to_numpy(), fe, fh, notional)
        fnet = canonical_net_bp(f["net"], TABLE_COST_BP, fc["total_bp"])
        res["前向き"] = {
            rule: {
                "件数": int((f["rule"] == rule).sum()),
                "表の費用後bp": round(float(f.loc[f["rule"] == rule, "net"].mean()), 2),
                "正本の費用後bp": round(float(fnet[(f["rule"] == rule).to_numpy()].mean()), 2),
                "正本の費用後の円の合計": round(
                    float(fnet[(f["rule"] == rule).to_numpy()].sum() * notional / 1e4)
                ),
            }
            for rule in sorted(f["rule"].unique())
        }
        print("== 前向き", res["前向き"])
        seen = observed_spread(args.book, f["sym"], fe, fe + fh)
        ok = np.isfinite(seen)
        assumed = fc["spread_bp"].to_numpy()
        res["前向きの実際の価格差"] = {
            "気配がそろう件数": int(ok.sum()),
            "全件数": len(f),
            "銘柄": sorted(f["sym"].unique().tolist()),
            "実際の平均bp": round(float(seen[ok].mean()), 3),
            "表(中央値)の平均bp": round(float(assumed[ok].mean()), 3),
            "実際が表より大きい割合": round(float((seen[ok] > assumed[ok]).mean()), 3),
        }
        print("== 前向きの実際の価格差", res["前向きの実際の価格差"])
    args.out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
