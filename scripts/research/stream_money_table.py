"""流れの円の1表(R27、Issue #66)。3規則、先行遅行、キャリー、決済日の流れを、費用の正本で並べる。

固定値: config/stream_money_table.toml(測る前に固定)。
入力: R16の2つの取引表(非公開)、results/flows/xlag_canonical.json(R26)、
results/fx_em_carry/daily.csv、results/streams/flow_settlement.csv。
円は元手10万円。「固定の建玉の年の円」は建玉を変えない足し算、「分布」は日の割合を掛け合わせる
1年後の分布(全部の流れで同じ関数と乱数)です。
最初に、R16の年+13,115円、キャリーの固定4bpの列と年+12,409円、決済日の231回の平均を再現し、
合わなければ止まります。
出力: 標準出力と results/flows/stream_money_table.json。投資の助言ではありません。
"""

import argparse
import datetime as dt
import json
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import disc3_canonical_rescore as rescore  # noqa: E402
import r17_growth_frontier as r17  # noqa: E402

from fx_trader.analysis.inference_overfit import hac_tstat  # noqa: E402
from fx_trader.costs import canonical_net_bp, load_cost_model, load_fx_cost_model  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CAPITAL = r17.CAPITAL_JPY
EPOCH = dt.date(1970, 1, 1)
# 日の損益の列(小数8桁)を戻す時の許す差
CSV_TOLERANCE = 2e-8


# {
#   "責務": {"carry_pnl": "持った日の損益から、持ち高が変わる日の片道の費用を引く"},
#   "引数": {"daily": "持ち続けた時の日の割合", "held": "持つ日の印(0か1)", "cost_oneway": "片道の費用の割合。1つの値か列"},
#   "戻り値": ["日の割合の列"]
# }
def carry_pnl(daily: np.ndarray, held: np.ndarray, cost_oneway) -> np.ndarray:
    switch = np.abs(np.diff(held, prepend=0.0))
    return held * daily - switch * cost_oneway


# {
#   "責務": {"recover_held": "常に持つ列と見送りありの列から、持ち続けた時の日の損益と持った日を戻す"},
#   "処理": [
#     "常に持つ列は初日にだけ片道の費用があるので、それを足し戻す",
#     "前の日の持ち高から、持つか持たないかのうち見送りありの値に合う方を選ぶ"
#   ],
#   "引数": {"always": "常に持つ列", "filtered": "見送りありの列", "half": "元の片道の費用の割合"},
#   "戻り値": ["持ち続けた時の日の割合", "持った日の印"],
#   "エラー": ["どちらにも合わない日、どちらにも合う日がある時(ValueError)"]
# }
def recover_held(always: np.ndarray, filtered: np.ndarray, half: float):
    daily = np.array(always, dtype=np.float64)
    daily[0] += half
    held = np.zeros(len(daily))
    before = 0.0
    for t, value in enumerate(filtered):
        fits = [
            h
            for h in (0.0, 1.0)
            if abs(h * daily[t] - abs(h - before) * half - value) < CSV_TOLERANCE
        ]
        if len(fits) != 1:
            raise ValueError(f"持った日を戻せません: {t}行目(合う候補 {len(fits)}個)")
        held[t] = before = fits[0]
    return daily, held


# {
#   "責務": {"calendar_series": "日の番号つきの値を、期間の全部の暦日へ置く。同じ日は足し、値のない日は0"},
#   "引数": {"day": "日の番号", "value": "値", "first": "期間の最初の日の番号", "end": "期間の終わり(含まない)"},
#   "戻り値": ["暦日ごとの値"]
# }
def calendar_series(day: np.ndarray, value: np.ndarray, first: int, end: int) -> np.ndarray:
    out = np.zeros(end - first)
    keep = (day >= first) & (day < end)
    np.add.at(out, day[keep] - first, value[keep])
    return out


# {
#   "責務": {"money_row": "日の割合(建玉=元手)の列を、固定の建玉の円と複利の分布にする"},
#   "引数": {"r": "日の割合", "lev": "建玉の倍率", "dpy": "1年の行数", "paths": "経路の数", "seed": "乱数の種"},
#   "戻り値": ["固定の建玉の円、日の平均のHACのt値、R17の関数の分布を持つ辞書"]
# }
def money_row(r: np.ndarray, lev: float, dpy: float, paths: int = 10000, seed: int = 1) -> dict:
    yen = r * lev * CAPITAL
    total = np.cumsum(yen)
    return {
        "倍率": lev,
        "行数": int(len(r)),
        "年数": round(len(r) / dpy, 3),
        "固定の建玉の年の円": float(yen.sum() / (len(r) / dpy)),
        "固定の建玉の最悪日の円": float(yen.min()),
        "固定の建玉の最大の落ち込みの円": float(
            np.max(np.maximum.accumulate(np.maximum(total, 0.0)) - total)
        ),
        "日の円のHACのt値": float(hac_tstat(yen)["t"]),
        "分布": r17.year_distribution(r, None, dpy, lev, n=paths, seed=seed),
    }


# {
#   "責務": {"decide": "固定した合否を返す"},
#   "引数": {"main": "主の版の日の平均", "stress": "辛い版の日の平均", "t": "主の版のHACのt値", "min_t": "必要なt値"},
#   "戻り値": ["対象外、候補、保留のどれか"]
# }
def decide(main: float, stress: float, t: float, min_t: float) -> str:
    if not main > 0:
        return "対象外"
    return "候補" if stress > 0 and t >= min_t else "保留"


# {
#   "責務": {"load_three_rules": "R16の固定版と同じ取引表、暦日、1取引の円を作る"},
#   "引数": {"disc": "取引表", "oos": "追加の期間の取引表", "delay": "遅れの区分", "before": "この日より前", "lev": "倍率の上限"},
#   "戻り値": ["取引表", "全部の暦日の番号", "1取引の建玉(円)"]
# }
def load_three_rules(disc: Path, oos: Path, delay: str, before: str, lev: float):
    cut = pd.Timestamp(before, tz="UTC").value // 10**6
    t = rescore.load([disc, oos], delay, 0, cut)
    days = np.arange(t["day"].min(), t["day"].max() + 1)
    hold = (t["rule"].map(rescore.HOLD_MIN) * 60_000).to_numpy()
    _, most = rescore.p99_concurrent(t["ts"].to_numpy(), hold)
    return t, days, lev * CAPITAL / most


# {
#   "責務": {"_entry": "表の1行を、値幅・円・分布・合否にまとめる"},
#   "引数": {"edge": "主の版の1件の費用後bp", "stress_edge": "辛い版の1件の費用後bp", "unit": "1件の数え方", "count": "件数", "main": "主の版のmoney_rowの辞書", "stress": "辛い版のmoney_rowの辞書", "min_t": "必要なt値", "note": "期間と前提"},
#   "戻り値": ["行の辞書"]
# }
def _entry(edge, stress_edge, unit, count, main, stress, min_t, note) -> dict:
    return {
        "数え方": unit,
        "件数": int(count),
        "主の版bp": float(edge),
        "辛い版bp": float(stress_edge),
        "主の版": main,
        "辛い版": stress,
        "区分": decide(
            main["固定の建玉の年の円"],
            stress["固定の建玉の年の円"],
            main["日の円のHACのt値"],
            min_t,
        ),
        "前提": note,
    }


# {
#   "責務": {"three_rule_rows": "3規則の合計と規則ごとの行を、費用の正本の中央値と75%点で作る"},
#   "処理": ["表の仮定の年の円を再現する", "日の円を元手に対する割合にして、倍率1の行として測る"],
#   "引数": {"cfg": "固定値", "disc": "取引表", "oos": "追加の期間の取引表"},
#   "戻り値": ["行の辞書", "再現の値"],
#   "エラー": ["R16の値を再現できない時(AssertionError)"]
# }
def three_rule_rows(cfg: dict, disc: Path, oos: Path):
    c, dist = cfg["three_rules"], cfg["distribution"]
    t, days, notional = load_three_rules(disc, oos, c["delay"], c["before"], c["leverage"])
    table = rescore.score(t, t["net"].to_numpy(), notional, c["leverage"], days)
    if abs(table["年換算円"] - c["table_year_jpy"]) > 1:
        raise AssertionError(f"R16の固定版を再現できません: {table['年換算円']}")
    model = load_cost_model()
    entry = t["ts"].to_numpy() + rescore.DELAY_MS
    hold = (t["rule"].map(rescore.HOLD_MIN) * 60_000).to_numpy()
    nets = {}
    for key in ("main", "stress"):
        cost = model.table(
            t["sym"].to_numpy(), entry, hold, notional, quantile=c[f"{key}_quantile"]
        )
        nets[key] = canonical_net_bp(t["net"], rescore.TABLE_COST_BP, cost["total_bp"])
    rows = {}
    groups = {"3規則の合計": np.ones(len(t), dtype=bool)}
    groups |= {rule: (t["rule"] == rule).to_numpy() for rule in sorted(t["rule"].unique())}
    for name, mask in groups.items():
        money = {}
        for key, net in nets.items():
            part = t[mask].assign(net=net[mask])
            pnl, _ = rescore.allocate(part, c["leverage"], 1, notional, slip=False)
            daily = calendar_series(part["day"].to_numpy(), pnl, int(days[0]), int(days[-1]) + 1)
            money[key] = money_row(daily / CAPITAL, 1.0, 365.0, dist["paths"], dist["seed"])
            money[key]["倍率"] = c["leverage"]
        rows[name] = _entry(
            nets["main"][mask].mean(),
            nets["stress"][mask].mean(),
            "取引1件",
            mask.sum(),
            money["main"],
            money["stress"],
            cfg["min_t"],
            f"{len(days)}日。建玉は1件{notional:,.0f}円(倍率{c['leverage']:g}の固定版)",
        )
    return rows, {"R16の表の仮定の年の円": table["年換算円"]}


# {
#   "責務": {"lead_lag_rows": "R26の結果の7口座を、同じ表の形にする"},
#   "引数": {"cfg": "固定値", "path": "R26の結果"},
#   "戻り値": ["行の辞書"],
#   "エラー": ["分布の本数と乱数がR17の関数の既定と違う時(ValueError)"]
# }
def lead_lag_rows(cfg: dict, path: Path) -> dict:
    # R26はR17の関数を既定の本数と乱数で呼んでいる。固定値を変えたらR26を測り直す
    if (cfg["distribution"]["paths"], cfg["distribution"]["seed"]) != (10000, 1):
        raise ValueError("先行遅行の分布はR26の本数10000と乱数1の値です")
    done = json.loads(path.read_text(encoding="utf-8"))
    c = cfg["lead_lag"]
    rows = {}
    for name, account in done["口座"].items():
        money = {}
        for key in ("main", "stress"):
            version = c[f"{key}_version"]
            v = account["版"][version]
            money[key] = {
                "倍率": account["分布"][version]["倍率"],
                "固定の建玉の年の円": v["年の円"],
                "固定の建玉の最悪日の円": v["最悪日の円"],
                "固定の建玉の最大の落ち込みの円": v["固定の建玉の最大の落ち込みの円"],
                "日の円のHACのt値": v["日の円のHACのt値"],
                "分布": account["分布"][version],
            }
        main = account["版"][c["main_version"]]
        rows[name] = _entry(
            main["1件の費用後bp"],
            account["版"][c["stress_version"]]["1件の費用後bp"],
            "取引1件",
            main["件数"],
            money["main"],
            money["stress"],
            cfg["min_t"],
            f"{main['日数']}日。建玉{done['固定値']['notional_jpy']:,}円(R26)",
        )
    return rows


# {
#   "責務": {"carry_rows": "MXN円の見送りありを、固定4bpを外して正本の費用で測る"},
#   "処理": [
#     "日の列から持った日を戻し、固定4bpで元の列と年の円を再現する",
#     "建て替えの日に、日本時間の時の価格差と手数料と滑りの片道を引く",
#     "期間と倍率ごとに行を作る"
#   ],
#   "引数": {"cfg": "固定値", "path": "日の損益のCSV"},
#   "戻り値": ["行の辞書", "再現と分解の値"],
#   "エラー": ["元の列か年の円を再現できない時(AssertionError)"]
# }
def carry_rows(cfg: dict, path: Path):
    c, dist = cfg["carry"], cfg["distribution"]
    d = pd.read_csv(path)
    name = c["symbol"].split("_")[0]
    half = c["old_roundtrip_bp"] / 2 / 1e4
    old = d[f"{name}:filtered"].to_numpy()
    daily, held = recover_held(d[f"{name}:always"].to_numpy(), old, half)
    gap = float(np.max(np.abs(carry_pnl(daily, held, half) - old)))
    if gap > CSV_TOLERANCE:
        raise AssertionError(f"キャリーの元の列を再現できません: 差{gap}")
    dates = [dt.date.fromisoformat(x) for x in d["day"]]
    number = np.array([(x - EPOCH).days for x in dates], dtype=np.int64)

    # 期間の印と、R17と同じ数え方の1年の行数
    def span(period):
        a, b = (dt.date.fromisoformat(x) for x in period)
        keep = np.array([a <= x < b for x in dates])
        inside = [x for x, k in zip(dates, keep, strict=True) if k]
        years = (inside[-1] - inside[0]).days / 365.25
        return keep, years

    keep, years = span(c["reproduce_period"])
    again = float((np.prod(1 + old[keep]) ** (1 / years) - 1) * CAPITAL)
    if abs(again - c["reproduce_year_jpy"]) > c["reproduce_tolerance_jpy"]:
        raise AssertionError(f"キャリーの年の円を再現できません: {again:.0f}")
    ts = number * 86_400_000 + c["execution_hour_utc"] * 3_600_000
    rows, parts = (
        {},
        {"固定4bpの複利の年の円(2019年〜・1倍)": again, "固定4bpの列との最大の差": gap},
    )
    for lev in c["leverages"]:
        net, costs = {}, {}
        for key in ("main", "stress"):
            model = load_fx_cost_model(slip_roundtrip_bp=c[f"{key}_slip_roundtrip_bp"])
            table = model.table(
                [c["symbol"]] * len(d),
                ts,
                0,
                lev * CAPITAL,
                venue="gmo_fx",
                quantile=c[f"{key}_quantile"],
            )
            costs[key] = table
            net[key] = carry_pnl(daily, held, table["total_bp"].to_numpy() / 2 / 1e4)
        for period in c["periods"]:
            keep, years = span(period)
            dpy = int(keep.sum()) / years
            money = {
                key: money_row(net[key][keep], lev, dpy, dist["paths"], dist["seed"]) for key in net
            }
            held_days = held[keep].sum()
            switches = int(np.abs(np.diff(held, prepend=0.0))[keep].sum())
            label = f"キャリーMXN円 {period[0][:4]}年〜 {lev:g}倍"
            rows[label] = _entry(
                net["main"][keep].sum() / held_days * 1e4,
                net["stress"][keep].sum() / held_days * 1e4,
                "持った1日",
                held_days,
                money["main"],
                money["stress"],
                cfg["min_t"],
                f"{period[0]}〜{period[1]}。建て替え{switches}回",
            )
            gross = (held * daily)[keep]
            parts[label] = {
                "費用の前の固定の建玉の年の円": float(gross.sum() / years * lev * CAPITAL),
                "正本の費用の年の円": float(
                    (gross - net["main"][keep]).sum() / years * lev * CAPITAL
                ),
                "固定4bpの版の年の円": float(old[keep].sum() / years * lev * CAPITAL),
                "建て替えの回数": switches,
                "持った日の割合": float(held[keep].mean()),
                "往復の費用bp(主の版)": float(costs["main"]["total_bp"].mean()),
                "往復の費用bp(辛い版)": float(costs["stress"]["total_bp"].mean()),
                "年ごとの固定の建玉の円": {
                    str(y): float(
                        net["main"][keep & np.array([x.year == y for x in dates])].sum()
                        * lev
                        * CAPITAL
                    )
                    for y in sorted({x.year for x, k in zip(dates, keep, strict=True) if k})
                },
            }
    return rows, parts


# {
#   "責務": {"settlement_rows": "決済日の仲値の後の売りを、GMOの期間の暦日で測る"},
#   "処理": [
#     "GMOの期間の回数と平均を再現する",
#     "表が引いた手数料を足し戻し、正本の手数料と滑りを引く。価格差は値に入っているので足さない",
#     "値のない暦日を0にして、倍率ごとに行を作る"
#   ],
#   "引数": {"cfg": "固定値", "path": "日の流れのCSV"},
#   "戻り値": ["行の辞書", "再現と分解の値"],
#   "エラー": ["回数と平均を再現できない時(AssertionError)"]
# }
def settlement_rows(cfg: dict, path: Path):
    c, dist = cfg["settlement"], cfg["distribution"]
    s = pd.read_csv(path)
    a, b = ((dt.date.fromisoformat(c[k]) - EPOCH).days for k in ("after", "before"))
    s = s[(s["day"] >= a) & (s["day"] < b)]
    day, value = s["day"].to_numpy(), s["pnl_bp"].to_numpy()
    if len(s) != c["reproduce_events"] or abs(value.mean() - c["reproduce_mean_bp"]) > 0.005:
        raise AssertionError(f"決済日の流れを再現できません: {len(s)}回 {value.mean():.3f}bp")
    nets, costs = {}, {}
    for key in ("main", "stress"):
        model = load_fx_cost_model(slip_roundtrip_bp=c[f"{key}_slip_roundtrip_bp"])
        # 束の4通貨は手数料が同じ。価格差は買値と売値の値に入っている
        table = model.table(["USD_JPY"] * len(s), 0, 0, 1e6, venue="gmo_fx", spread_in_price=True)
        fee = float(table["fee_bp"].iloc[0])
        nets[key] = canonical_net_bp(value, fee, table["total_bp"])
        costs[key] = float(table["total_bp"].iloc[0])
    rows, parts = (
        {},
        {
            "回数": len(s),
            "表の1回の平均bp": float(value.mean()),
            "往復の費用bp(主の版、手数料)": costs["main"],
            "往復の費用bp(辛い版)": costs["stress"],
            "年ごとの1回の平均bp": {
                str(k): float(v)
                for k, v in pd.Series(nets["main"])
                .groupby(pd.to_datetime(day, unit="D").year)
                .mean()
                .items()
            },
        },
    )
    for lev in c["leverages"]:
        money = {
            key: money_row(
                calendar_series(day, net, a, b) * 1e-4, lev, 365.0, dist["paths"], dist["seed"]
            )
            for key, net in nets.items()
        }
        rows[f"決済日の仲値の後の売り {lev:g}倍"] = _entry(
            nets["main"].mean(),
            nets["stress"].mean(),
            "決済日1回(4通貨の束)",
            len(s),
            money["main"],
            money["stress"],
            cfg["min_t"],
            f"{c['after']}〜{c['before']}(GMOの期間)",
        )
    return rows, parts


# {
#   "責務": {"main": "全部の流れを再現して測り、1表と分解を書く"},
#   "引数": [],
#   "戻り値": [],
#   "エラー": ["どれかの再現に失敗した時(AssertionError)"],
#   "副作用": {"ファイル": "--out の結果を書く"}
# }
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--disc", type=Path, default=ROOT / "results/discovery/disc3_trades_all.csv")
    ap.add_argument("--oos", type=Path, required=True)
    ap.add_argument("--lead-lag", type=Path, default=ROOT / "results/flows/xlag_canonical.json")
    ap.add_argument("--carry", type=Path, default=ROOT / "results/fx_em_carry/daily.csv")
    ap.add_argument("--settlement", type=Path, default=ROOT / "results/streams/flow_settlement.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "results/flows/stream_money_table.json")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = tomllib.loads((ROOT / "config" / "stream_money_table.toml").read_text(encoding="utf-8"))
    three, repro = three_rule_rows(cfg, args.disc, args.oos)
    lead = lead_lag_rows(cfg, args.lead_lag)
    carry, carry_parts = carry_rows(cfg, args.carry)
    settle, settle_parts = settlement_rows(cfg, args.settlement)
    rows = three | lead | carry | settle
    out = {
        "固定値": cfg,
        "表": rows,
        "再現": repro,
        "キャリーの分解": carry_parts,
        "決済日の分解": settle_parts,
    }
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for name, row in rows.items():
        m, s = row["主の版"], row["辛い版"]
        d = m["分布"]
        print(
            f"{name} | {row['件数']} | {row['主の版bp']:+.2f}/{row['辛い版bp']:+.2f}bp | "
            f"年 {m['固定の建玉の年の円']:+,.0f}/{s['固定の建玉の年の円']:+,.0f}円 | "
            f"最悪日 {m['固定の建玉の最悪日の円']:,.0f} 落ち込み {m['固定の建玉の最大の落ち込みの円']:,.0f} | "
            f"t={m['日の円のHACのt値']:.2f} | 1年後 {d['1年後の円_中央']:,.0f} "
            f"({d['1年後の円_5%点']:,.0f}) 半分 {d['途中で半分を割る確率']:.4f}/"
            f"{s['分布']['途中で半分を割る確率']:.4f} | {row['区分']}"
        )
    print(json.dumps(repro, ensure_ascii=False))
    print(json.dumps(carry_parts, ensure_ascii=False, indent=1))
    print(json.dumps(settle_parts, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
