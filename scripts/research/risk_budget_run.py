"""流れのカードとリスク予算の配分器(R35、Issue #67)を、固定した合否で測り、分解する。

固定値: config/risk_budget.toml(測る前に固定)。設計: docs/features/risk-budget-allocator.md
入力: R16の2つの取引表(非公開)、GMOの1分足のDB、results/fx_em_carry/daily.csv、
results/streams/flow_settlement.csv。
前半でカードを作り、後半で固定の建て方と比べます。--cards-only は前半のカードだけを出します。
名前が「探索」で始まる版は、結果を見た後に足したもので、合否には使いません。
出力: 標準出力と results/allocation/cards.json、risk_budget.json(集計だけ)。投資の助言ではありません。
"""

import argparse
import datetime as dt
import json
import sqlite3
import sys
import tomllib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import disc3_canonical_rescore as rescore  # noqa: E402
import stream_money_table as smt  # noqa: E402

from fx_trader.allocation import budget as bg  # noqa: E402
from fx_trader.allocation import cards as cd  # noqa: E402
from fx_trader.costs import canonical_net_bp, load_cost_model, load_fx_cost_model  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DAY_MS = 86_400_000
# R16の暦日は、時刻に2時間を足した日
DAY_SHIFT_MS = 7_200_000
QUANTILES = ("median", "p75")
# 探索の対照に使う、費用の安い銘柄と、前半にカードがある規則
CHEAP = ("BTC", "ETH", "XRP")
CARDED_RULES = ("disc_bounce60", "disc_spike60")
# 対照で費用の判定を必ず通すための値幅(bp)
ALWAYS_BP = 1000.0


# {
#   "責務": {"day_number": "日付の文字列を、1970-01-01からの日の番号にする"},
#   "引数": {"text": "YYYY-MM-DD"},
#   "戻り値": ["日の番号"]
# }
def day_number(text: str) -> int:
    return (dt.date.fromisoformat(text) - smt.EPOCH).days


# {
#   "責務": {"monthly_prices": "取引ごとに、建てる時刻より前に閉じた、その月の最初の1分足の価格を返す"},
#   "処理": ["その月の足がまだ閉じていなければ前の月を使う", "どちらもなければNaN(上場前など)"],
#   "引数": {"db": "足のDB", "symbols": "銘柄の列", "entry_ms": "建てる時刻の列"},
#   "戻り値": ["価格(円)の配列"]
# }
def monthly_prices(db: Path, symbols, entry_ms) -> np.ndarray:
    con = sqlite3.connect(f"file:{db.resolve().as_posix()}?mode=ro", uri=True)
    query = (
        "select start_ms, close from bars where source='gmo_crypto' and symbol=? and timeframe='1m'"
        " and price_type='trade' and start_ms>=? and start_ms<? order by start_ms limit 1"
    )
    found: dict = {}

    # その銘柄の、月の最初の足(なければNone)。同じ月は1回だけ読む
    def first_bar(symbol: str, month: np.datetime64):
        if (symbol, month) not in found:
            a, b = (
                m.astype("datetime64[ms]").astype(np.int64)
                for m in (month, month + np.timedelta64(1, "M"))
            )
            found[(symbol, month)] = con.execute(query, (symbol, int(a), int(b))).fetchone()
        return found[(symbol, month)]

    out = np.full(len(symbols), np.nan)
    for i, (symbol, ms) in enumerate(zip(symbols, entry_ms, strict=True)):
        month = np.datetime64(int(ms), "ms").astype("datetime64[M]")
        for m in (month, month - np.timedelta64(1, "M")):
            row = first_bar(symbol, m)
            if row is not None and row[0] + 60_000 <= ms:
                out[i] = float(row[1])
                break
    con.close()
    return out


# {
#   "責務": {"last_closed_prices": "取引ごとに、建てる時刻より前に閉じた直近の1分足の価格を返す(価格の近似の確認用)"},
#   "引数": {"db": "足のDB", "symbols": "銘柄の列", "entry_ms": "建てる時刻の列", "max_age_ms": "足の始まりをさかのぼる上限"},
#   "戻り値": ["価格(円)の配列。閉じた足がないか古すぎればNaN"]
# }
def last_closed_prices(db: Path, symbols, entry_ms, max_age_ms: int) -> np.ndarray:
    con = sqlite3.connect(f"file:{db.resolve().as_posix()}?mode=ro", uri=True)
    query = (
        "select close from bars where source='gmo_crypto' and symbol=? and timeframe='1m'"
        " and price_type='trade' and start_ms<=? and start_ms>=? order by start_ms desc limit 1"
    )
    out = np.full(len(symbols), np.nan)
    for i, (symbol, ms) in enumerate(zip(symbols, entry_ms, strict=True)):
        closed = int(ms) - 60_000
        row = con.execute(query, (symbol, closed, closed - max_age_ms)).fetchone()
        if row is not None:
            out[i] = float(row[0])
    con.close()
    return out


# {
#   "責務": {"prepare": "R16の取引表に、建てる時刻、正本の費用の格子、価格、最小の数量を付ける"},
#   "処理": [
#     "R16の仮定の年の円を再現する",
#     "費用は中央値と75%点で、格子の建玉とR16の1件の建玉を引く"
#   ],
#   "引数": {"cfg": "固定値", "r27": "R27の固定値", "disc": "取引表", "oos": "追加の取引表", "db": "足のDB"},
#   "戻り値": ["取引表と費用などの辞書"],
#   "エラー": ["R16の値を再現できない時(AssertionError)"]
# }
def prepare(cfg: dict, r27: dict, disc: Path, oos: Path, db: Path) -> dict:
    c, three = cfg["three_rules"], r27["three_rules"]
    t, days, notional = smt.load_three_rules(disc, oos, c["delay"], three["before"], c["leverage"])
    again = rescore.score(t, t["net"].to_numpy(), notional, c["leverage"], days)["年換算円"]
    if abs(again - three["table_year_jpy"]) > 1:
        raise AssertionError(f"R16の固定版を再現できません: {again}")
    entry = t["ts"].to_numpy() + rescore.DELAY_MS
    hold = (t["rule"].map(rescore.HOLD_MIN) * 60_000).to_numpy()
    sym = t["sym"].to_numpy()
    grid = np.array(cfg["budget"]["notional_grid_jpy"], dtype=float)
    model = load_cost_model()
    cost, ref = {}, {}
    for q in QUANTILES:
        cost[q] = np.column_stack(
            [model.table(sym, entry, hold, g, quantile=q)["total_bp"].to_numpy() for g in grid]
        )
        ref[q] = model.table(sym, entry, hold, notional, quantile=q)["total_bp"].to_numpy()
    units = tomllib.loads((ROOT / "config/gmo_symbols.toml").read_text(encoding="utf-8"))
    table = pd.DataFrame(
        {
            "ts": entry,
            "exit": entry + hold,
            "rule": t["rule"],
            "sym": t["sym"],
            "net": canonical_net_bp(t["net"], rescore.TABLE_COST_BP, ref["median"]),
            "gross": t["net"].to_numpy() + rescore.TABLE_COST_BP,
            "cost_ref": ref["median"],
            "day": t["day"],
            "荒さ": t["荒さ"],
            "JST時間帯": t["JST時間帯"],
            "強さ": t["強さ"],
        }
    )
    return {
        "table": table,
        "net_p75": np.asarray(canonical_net_bp(t["net"], rescore.TABLE_COST_BP, ref["p75"])),
        "cost": cost,
        "grid": grid,
        "notional": float(notional),
        "price": monthly_prices(db, sym, entry),
        "price_last": last_closed_prices(db, sym, entry, DAY_MS),
        "unit": np.array([units["min_units"][s] for s in sym], dtype=float),
        "再現": {"R16の表の仮定の年の円": again, "R16の1件の建玉の円": float(notional)},
    }


# {
#   "責務": {"card_config": "カードの関数へ渡す固定値をまとめる"},
#   "引数": {"cfg": "固定値"},
#   "戻り値": ["辞書"]
# }
def card_config(cfg: dict) -> dict:
    c, b = cfg["three_rules"], cfg["budget"]
    return {
        "min_trades": c["min_trades"],
        "sign_disagree_factor": c["sign_disagree_factor"],
        "session_hours": c["session_hours"],
        "adverse_quantile": b["adverse_quantile"],
        "adverse_floor_bp": b["adverse_floor_bp"],
    }


# {
#   "責務": {"period_money": "期間の取引ごとの円を、年の円と分布にまとめる"},
#   "引数": {
#     "cfg": "固定値", "day": "取引の日の番号", "pnl": "取引ごとの円", "notional": "取引ごとの建玉",
#     "first": "期間の最初の日", "end": "期間の終わり(含まない)"
#   },
#   "戻り値": ["指標の辞書"]
# }
def period_money(cfg: dict, day, pnl, notional, first: int, end: int) -> dict:
    dist = cfg["distribution"]
    daily = smt.calendar_series(day, pnl, first, end)
    if not np.any(daily):
        # 何も建てない版(現金)は、分布の関数が分散0で計算できないので、そのままの値を返す
        flat = dict.fromkeys(
            ("年の円", "最悪日の円", "最大の落ち込みの円", "半分を割る確率", "元本割れの確率"), 0.0
        )
        flat["年の円の95%区間"] = [0.0, 0.0]
        held = {"1年後の円_中央": cfg["capital_jpy"], "1年後の円_5%点": cfg["capital_jpy"]}
        rest = {"件数": 0, "建玉の合計": 0.0, "平均の建玉": 0.0, "建玉あたりの費用後bp": 0.0}
        return flat | held | rest | {"日の円のHACのt値": 0.0}
    m = smt.money_row(daily / cfg["capital_jpy"], 1.0, 365.0, dist["paths"], dist["seed"])
    taken = notional > 0
    total = float(notional[taken].sum())
    d = m["分布"]
    year, t = m["固定の建玉の年の円"], m["日の円のHACのt値"]
    half = 1.96 * abs(year / t) if t else 0.0
    return {
        "年の円": year,
        "年の円の95%区間": [year - half, year + half],
        "最悪日の円": m["固定の建玉の最悪日の円"],
        "最大の落ち込みの円": m["固定の建玉の最大の落ち込みの円"],
        "日の円のHACのt値": m["日の円のHACのt値"],
        "半分を割る確率": d["途中で半分を割る確率"],
        "1年後の円_中央": d["1年後の円_中央"],
        "1年後の円_5%点": d["1年後の円_5%点"],
        "元本割れの確率": d["元本割れの確率"],
        "件数": int(taken.sum()),
        "建玉の合計": total,
        "平均の建玉": total / max(int(taken.sum()), 1),
        "建玉あたりの費用後bp": float(pnl.sum() / total * 1e4) if total else 0.0,
    }


# {
#   "責務": {"trades_of": "期間の取引を、配分器の入力にする"},
#   "引数": {"data": "prepareの結果", "mask": "期間の印", "edge": "値幅", "adverse": "不利な動き", "conc": "同時件数"},
#   "戻り値": ["配分器の入力"]
# }
def trades_of(data: dict, mask: np.ndarray, edge, adverse, conc) -> bg.Trades:
    t = data["table"][mask]
    return bg.Trades(
        ts=t["ts"].to_numpy(),
        exit=t["exit"].to_numpy(),
        edge_gross_bp=edge,
        cost_bp=data["cost"]["median"][mask],
        gross_bp=t["gross"].to_numpy(),
        adverse=adverse,
        expected_concurrency=conc,
        price=data["price"][mask],
        min_unit=data["unit"][mask],
    )


# {
#   "責務": {"walk_forward_inputs": "半年ごとに、それより前に決済した取引でカードを作り直して入力を作る"},
#   "引数": {"data": "prepareの結果", "mask": "評価の期間の印", "cfg": "カードの固定値"},
#   "戻り値": ["値幅", "不利な動き", "同時件数"]
# }
def walk_forward_inputs(data: dict, mask: np.ndarray, cfg: dict):
    table = data["table"]
    part = table[mask]
    when = pd.to_datetime(part["day"], unit="D")
    half = (when.dt.year * 2 + (when.dt.month > 6)).to_numpy()
    edge, adverse, conc = (np.zeros(len(part)) for _ in range(3))
    for h in np.unique(half):
        year, second = divmod(int(h), 2)
        start = day_number(f"{year}-{7 if second else 1:02d}-01")
        start = max(start, int(part["day"].min()))
        built = cd.build_cards(table, start * DAY_MS - DAY_SHIFT_MS, cfg)
        now = half == h
        edge[now], adverse[now] = cd.card_inputs(part[now], built, cfg)
        conc[now] = cd.expected_concurrency(part[now], built, cfg)
    return edge, adverse, conc


# {
#   "責務": {"decompose": "後半の勝ち負けを、カードの値の残り方、流れ、見送りの理由に分ける"},
#   "引数": {
#     "data": "prepareの結果", "mask": "後半の印", "built": "前半のカード", "result": "配分の結果",
#     "edge": "配分器へ渡した値幅", "years": "後半の年数"
#   },
#   "戻り値": ["分解の辞書"]
# }
def decompose(data: dict, mask, built: dict, result: bg.Result, edge, years: float) -> dict:
    t = data["table"][mask].reset_index(drop=True)
    names = (t["rule"] + "|" + t["sym"]).to_numpy()
    taken = result.notional > 0
    funded = edge > 0
    flows = {}
    for name in sorted(set(names)):
        at = names == name
        card = built["cards"].get(name)
        flows[name] = {
            "前半の件数": card["件数"] if card else 0,
            "前半の費用後bp": card["値幅bp"] if card else None,
            "縮めた費用後bp": card["縮めた値幅bp"] if card and card["縮めの重み"] > 0 else 0.0,
            "後半の件数": int(at.sum()),
            "後半の費用後bp": float(t["net"][at].mean()),
            "後半の費用の前bp": float(t["gross"][at].mean()),
            "建てた件数": int((at & taken).sum()),
            "建てた分の年の円": float(result.pnl[at].sum() / years),
        }
    groups = {
        "建てた取引": taken,
        "配る流れで見送った取引": funded & ~taken,
        "配らない流れの取引": ~funded,
    }
    return {
        "流れごと": flows,
        "見送りの理由": result.reasons,
        "組ごと": {
            k: {
                "件数": int(m.sum()),
                "費用の前bp": float(t["gross"][m].mean()) if m.any() else None,
                "費用が中央値の時の費用後の平均bp": float(t["net"][m].mean()) if m.any() else None,
            }
            for k, m in groups.items()
        },
        "規則ごとの年の円": {
            str(r): float(result.pnl[(t["rule"] == r).to_numpy()].sum() / years)
            for r in sorted(t["rule"].unique())
        },
        "年ごとの円": {
            str(y): float(v)
            for y, v in pd.Series(result.pnl)
            .groupby(pd.to_datetime(t["day"], unit="D").dt.year)
            .sum()
            .items()
        },
    }


# {
#   "責務": {"binding": "建てた取引で、容量の最適点と予算の割り当てのどちらが建玉を決めたかを数える"},
#   "引数": {"t": "配分器の入力", "limits": "上限", "result": "配分の結果"},
#   "戻り値": ["理由ごとの件数と、見込みの値幅と費用の平均"]
# }
def binding(t: bg.Trades, limits: bg.Limits, result: bg.Result) -> dict:
    taken = np.flatnonzero(result.notional > 0)
    capacity = np.array(
        [bg.capacity_notional(limits.grid_jpy, t.edge_gross_bp[i], t.cost_bp[i])[0] for i in taken]
    )
    share = limits.day_budget_jpy / (t.expected_concurrency[taken] * t.adverse[taken])
    return {
        "容量の最適点": int((capacity <= share).sum()),
        "予算÷見込みの同時件数": int((capacity > share).sum()),
        "容量の最適点の中央値円": float(np.median(capacity)),
        "予算の割り当ての中央値円": float(np.median(share)),
        "カードの費用の前の値幅の平均bp": float(t.edge_gross_bp[taken].mean()),
        "実現の費用の前の値幅の平均bp": float(t.gross_bp[taken].mean()),
    }


# {
#   "責務": {"open_usage": "建て方ごとの同時の建玉が、証拠金の上限(元手×倍率)をどれだけ超えるかを数える"},
#   "引数": {"t": "配分器の入力", "notional": "取引ごとの建玉", "cap": "証拠金の上限の建玉(円)"},
#   "戻り値": ["最大と中央の同時の建玉、上限を超える建ての割合"]
# }
def open_usage(t: bg.Trades, notional: np.ndarray, cap: float) -> dict:
    taken = notional > 0
    if not taken.any():
        return {
            "最大の同時の建玉円": 0.0,
            "同時の建玉の中央値円": 0.0,
            "上限を超える建ての割合": 0.0,
        }
    total = bg.open_notional(t, notional)[taken]
    return {
        "最大の同時の建玉円": float(total.max()),
        "同時の建玉の中央値円": float(np.median(total)),
        "上限を超える建ての割合": float((total > cap * (1 + 1e-9)).mean()),
    }


# {
#   "責務": {"price_gap": "月の最初の足の価格が、建てる直前の価格からどれだけ離れるかをまとめる"},
#   "引数": {"month": "月の最初の足の価格", "last": "直前の分足の価格"},
#   "戻り値": ["比べた件数、比の分位、1割を超えて離れる割合"]
# }
def price_gap(month: np.ndarray, last: np.ndarray) -> dict:
    both = np.isfinite(month) & np.isfinite(last)
    ratio = month[both] / last[both]
    points = (0.01, 0.05, 0.5, 0.95, 0.99)
    return {
        "比べた件数": int(both.sum()),
        "直前の価格がない件数": int((~np.isfinite(last)).sum()),
        "月の最初÷直前の分位": {str(q): float(np.quantile(ratio, q)) for q in points},
        "1割を超えて離れる割合": float((np.abs(ratio - 1) > 0.1).mean()),
    }


# {
#   "責務": {"three_rules": "前半のカードで後半を配分し、固定の建て方と現金と比べ、合否と分解を返す"},
#   "引数": {"cfg": "固定値", "data": "prepareの結果", "built": "前半のカード"},
#   "戻り値": ["結果の辞書"]
# }
def three_rules(cfg: dict, data: dict, built: dict) -> dict:
    c, b = cfg["three_rules"], cfg["budget"]
    table = data["table"]
    first, end = (day_number(x) for x in c["second_half"])
    mask = ((table["day"] >= first) & (table["day"] < end)).to_numpy()
    end = min(end, int(table["day"][mask].max()) + 1)
    years = (end - first) / 365.0
    part = table[mask]
    cc = card_config(cfg)
    limits = bg.Limits(cfg["capital_jpy"], c["leverage"], b["day_budget_jpy"], data["grid"])
    edge, adverse = cd.card_inputs(part, built, cc)
    inputs = trades_of(data, mask, edge, adverse, cd.expected_concurrency(part, built, cc))
    alloc = bg.run(inputs, limits)
    fix = bg.fixed(inputs, data["notional"], limits, min_quantity=True)
    walk = trades_of(data, mask, *walk_forward_inputs(data, mask, cc))
    explore = bg.run(walk, limits)
    # 探索の対照: カードの値幅を使わず、費用の安い3銘柄の同じ規則を、同じ予算の決まりで全部建てる
    cheap = (part["sym"].isin(CHEAP) & part["rule"].isin(CARDED_RULES)).to_numpy()
    plain = replace(inputs, edge_gross_bp=np.where(cheap, ALWAYS_BP, 0.0))
    control = bg.run(plain, limits)
    # 探索の対照: カードの値幅を使わず、カードのある流れを全部、同じ予算の決まりで建てる。
    # カードのない流れは、不利な動きが下限の値になり建玉が膨らむので、入れません
    known = (part["rule"] + "|" + part["sym"]).isin(list(built["cards"])).to_numpy()
    every = replace(inputs, edge_gross_bp=np.where(known, ALWAYS_BP, 0.0))
    no_card = bg.run(every, limits)
    # 探索: 価格を、建てる直前の分足にした版(配分器と固定)
    near = replace(inputs, price=data["price_last"][mask])
    near_alloc = bg.run(near, limits)
    near_fix = bg.fixed(near, data["notional"], limits, min_quantity=True)
    dear = data["cost"]["p75"][mask]
    as_is = np.full(len(part), data["notional"])
    versions = {
        "配分器": (
            alloc.notional,
            alloc.pnl,
            bg.reprice(inputs, alloc.notional, data["grid"], dear),
        ),
        "固定(最小の数量あり)": (
            fix.notional,
            fix.pnl,
            bg.reprice(inputs, fix.notional, data["grid"], dear),
        ),
        "固定(R16そのまま)": (
            as_is,
            as_is * part["net"].to_numpy() / 1e4,
            as_is * data["net_p75"][mask] / 1e4,
        ),
        "現金": (np.zeros(len(part)),) * 3,
        "探索: 安い3銘柄を全部": (
            control.notional,
            control.pnl,
            bg.reprice(plain, control.notional, data["grid"], dear),
        ),
        "探索: 半年ごとのカード": (
            explore.notional,
            explore.pnl,
            bg.reprice(walk, explore.notional, data["grid"], dear),
        ),
    }
    for name, given, result in (
        ("探索: 値幅を見ずにカードのある流れを全部", every, no_card),
        ("探索: 直前の分足の価格の配分器", near, near_alloc),
        ("探索: 直前の分足の価格の固定", near, near_fix),
    ):
        versions[name] = (
            result.notional,
            result.pnl,
            bg.reprice(given, result.notional, data["grid"], dear),
        )
    cap = cfg["capital_jpy"] * c["leverage"]
    day = part["day"].to_numpy()
    money = {
        name: {
            "主の版": period_money(cfg, day, pnl, size, first, end),
            "辛い版": period_money(cfg, day, stress, size, first, end),
        }
        for name, (size, pnl, stress) in versions.items()
    }
    base = money["固定(最小の数量あり)"]["主の版"]
    mine = money["配分器"]["主の版"]
    share = mine["建玉の合計"] / base["建玉の合計"] if base["建玉の合計"] else 0.0
    return {
        "期間": [c["second_half"][0], str(smt.EPOCH + dt.timedelta(days=end - 1))],
        "後半の件数": int(mask.sum()),
        "価格のない取引": int(np.isnan(data["price"][mask]).sum()),
        "配る流れの取引": int((edge > 0).sum()),
        "建玉の合計の比": share,
        "合否": bg.verdict(mine, base["年の円"], mine["件数"], share, cfg["verdict"]),
        "版": money,
        "同時の建玉": {
            name: open_usage(inputs, size, cap) for name, (size, _, _) in versions.items()
        },
        "カードのある流れの取引": int(known.sum()),
        "価格の近似": price_gap(data["price"][mask], data["price_last"][mask]),
        "見送りの理由": {"固定(最小の数量あり)": fix.reasons, "探索": explore.reasons},
        "建玉を決めた制約": binding(inputs, limits, alloc),
        "分解": decompose(data, mask, built, alloc, edge, years),
    }


# {
#   "責務": {"carry_inputs": "MXN円の持ち続けた時の日の割合、持つ日の印、版ごとの片道の費用を返す"},
#   "引数": {"cfg": "固定値", "r27": "R27の固定値", "path": "日の損益のCSV"},
#   "戻り値": ["日の番号", "日の割合", "持つ日の印", "版ごとの片道の費用の割合"]
# }
def carry_inputs(cfg: dict, r27: dict, path: Path):
    c = r27["carry"]
    d = pd.read_csv(path)
    name = c["symbol"].split("_")[0]
    daily, held = smt.recover_held(
        d[f"{name}:always"].to_numpy(),
        d[f"{name}:filtered"].to_numpy(),
        c["old_roundtrip_bp"] / 2 / 1e4,
    )
    day = np.array([day_number(x) for x in d["day"]], dtype=np.int64)
    ts = day * DAY_MS + c["execution_hour_utc"] * 3_600_000
    notional = cfg["virtual"]["carry_leverage_cap"] * cfg["capital_jpy"]
    half = {}
    for key in ("main", "stress"):
        model = load_fx_cost_model(slip_roundtrip_bp=c[f"{key}_slip_roundtrip_bp"])
        cost = model.table(
            [c["symbol"]] * len(d), ts, 0, notional, venue="gmo_fx", quantile=c[f"{key}_quantile"]
        )
        half[key] = cost["total_bp"].to_numpy() / 2 / 1e4
    return day, daily, held, half


# {
#   "責務": {"virtual_account": "キャリーと決済日の流れを、同じ元手と日の予算の仮想の口座にする"},
#   "処理": [
#     "不利な動きは前の行だけから出す",
#     "キャリーの建玉は予算と倍率の上限で決め、建玉の増減に片道の費用を引く",
#     "決済日の建玉は、共有の版ではキャリーが使った残りの予算で決める",
#     "単独、単独の足し算、共有を並べる"
#   ],
#   "引数": {"cfg": "固定値", "r27": "R27の固定値", "carry": "日の損益のCSV", "settle": "日の流れのCSV"},
#   "戻り値": ["結果の辞書"]
# }
def virtual_account(cfg: dict, r27: dict, carry: Path, settle: Path) -> dict:
    v, b, capital = cfg["virtual"], cfg["budget"], cfg["capital_jpy"]
    budget = b["day_budget_jpy"]
    floor = b["adverse_floor_bp"] / 1e4
    first, end = day_number(v["start"]), day_number(v["end"])

    # キャリー: 持たない日と、不利な動きが出せない日は建玉0
    day_c, daily, held, half = carry_inputs(cfg, r27, carry)
    adverse_c = bg.past_adverse(daily, b["adverse_quantile"], v["carry_adverse_min_rows"], floor)
    window = (day_c >= first) & (day_c < end)
    size = np.where(np.isfinite(adverse_c), budget / adverse_c, 0.0)
    position = held * np.minimum(size, v["carry_leverage_cap"] * capital) * window
    used = {int(d): float(p * a) for d, p, a in zip(day_c, position, adverse_c, strict=True) if p}

    # 決済日: 費用の正本の手数料と滑りに替える
    s = pd.read_csv(settle)
    r = r27["settlement"]
    day_s = s["day"].to_numpy()
    net_s = {}
    for key in ("main", "stress"):
        model = load_fx_cost_model(slip_roundtrip_bp=r[f"{key}_slip_roundtrip_bp"])
        cost = model.table(["USD_JPY"] * len(s), 0, 0, 1e6, venue="gmo_fx", spread_in_price=True)
        fee = float(cost["fee_bp"].iloc[0])
        net_s[key] = np.asarray(canonical_net_bp(s["pnl_bp"].to_numpy(), fee, cost["total_bp"]))
    adverse_s = bg.past_adverse(
        net_s["main"] / 1e4, b["adverse_quantile"], v["settlement_adverse_min_rows"], floor
    )
    inside = (day_s >= first) & (day_s < end)
    cap_s = v["settlement_leverage_cap"] * capital
    room = {
        "単独": np.full(len(s), float(budget)),
        "共有": np.array([max(0.0, budget - used.get(int(d), 0.0)) for d in day_s]),
    }
    sizes = {
        k: np.where(inside & np.isfinite(adverse_s), np.minimum(cap_s, x / adverse_s), 0.0)
        for k, x in room.items()
    }

    # 探索(順を入れ替える): 決済日の流れが先に予算を使い、その日のキャリーは残りに縮める
    spent = {
        int(d): float(n * a) for d, n, a in zip(day_s, sizes["単独"], adverse_s, strict=True) if n
    }
    left = np.array([max(0.0, budget - spent.get(int(d), 0.0)) for d in day_c])
    limit = np.where(np.isfinite(adverse_c), left / adverse_c, 0.0)
    second = np.minimum(position, held * limit)

    out = {}
    for key in ("main", "stress"):
        before = np.concatenate([[0.0], position[:-1]])
        pnl_c = position * daily - np.abs(position - before) * half[key]
        series = {"キャリー単独": smt.calendar_series(day_c, pnl_c, first, end)}
        for k, n in sizes.items():
            series[f"決済日 {k}"] = smt.calendar_series(day_s, n * net_s[key] / 1e4, first, end)
        series["単独の足し算(予算を超える日がある)"] = (
            series["キャリー単独"] + series["決済日 単独"]
        )
        series["共有の口座"] = series["キャリー単独"] + series["決済日 共有"]
        before = np.concatenate([[0.0], second[:-1]])
        pnl_2 = second * daily - np.abs(second - before) * half[key]
        series["探索: 決済日を先にする共有"] = (
            smt.calendar_series(day_c, pnl_2, first, end) + series["決済日 単独"]
        )
        label = "主の版" if key == "main" else "辛い版"
        days = np.arange(first, end)
        for name, x in series.items():
            money = period_money(cfg, days, x, (x != 0) * 1.0, first, end)
            keep = ("年の円", "最悪日の円", "最大の落ち込みの円", "日の円のHACのt値")
            keep += ("年の円の95%区間", "半分を割る確率", "1年後の円_中央", "1年後の円_5%点")
            out.setdefault(name, {})[label] = {k: money[k] for k in keep}
    events = inside & (sizes["単独"] > 0)
    over = sum(
        used.get(int(d), 0.0) + n * a > budget * (1 + 1e-9)
        for d, n, a in zip(day_s[events], sizes["単独"][events], adverse_s[events], strict=True)
    )
    held_days = window & (position > 0)
    return {
        "期間": [v["start"], v["end"]],
        "版": out,
        "キャリーの持った日": int(held_days.sum()),
        "キャリーの平均の建玉": float(position[held_days].mean()),
        "決済日の回数": int(events.sum()),
        "決済日の平均の建玉(単独)": float(sizes["単独"][events].mean()),
        "決済日の平均の建玉(共有)": float(sizes["共有"][events].mean()),
        "足し算がストレス損失の予算を超える決済日": int(over),
    }


# {
#   "責務": {"main": "前半のカードを作り、後半の比較と仮想の口座を測って書き出す"},
#   "引数": [],
#   "戻り値": [],
#   "副作用": {"ファイル": "--out の下に cards.json と risk_budget.json を書く"}
# }
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--disc", type=Path, default=ROOT / "results/discovery/disc3_trades_all.csv")
    ap.add_argument("--oos", type=Path, required=True)
    ap.add_argument("--db", type=Path, default=ROOT / "data/fx_trader.sqlite3")
    ap.add_argument("--carry", type=Path, default=ROOT / "results/fx_em_carry/daily.csv")
    ap.add_argument("--settlement", type=Path, default=ROOT / "results/streams/flow_settlement.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "results/allocation")
    ap.add_argument("--cards-only", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = tomllib.loads((ROOT / "config/risk_budget.toml").read_text(encoding="utf-8"))
    r27 = tomllib.loads((ROOT / "config/stream_money_table.toml").read_text(encoding="utf-8"))
    data = prepare(cfg, r27, args.disc, args.oos, args.db)
    cut = day_number(cfg["three_rules"]["second_half"][0]) * DAY_MS - DAY_SHIFT_MS
    built = cd.build_cards(data["table"], cut, card_config(cfg))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "cards.json").write_text(
        json.dumps(built, ensure_ascii=False, indent=1, allow_nan=True), encoding="utf-8"
    )
    print(json.dumps(data["再現"], ensure_ascii=False))
    for name, c in built["cards"].items():
        print(
            f"{name} n={c['件数']} 平均{c['値幅bp']:+.2f} se={c['標準誤差bp']} "
            f"w={c['縮めの重み']:.3f} 縮め{c['縮めた値幅bp']:+.2f} 費用{c['過去の平均の費用bp']:.2f} "
            f"不利{c['不利な動き99%bp']:.0f} 同時{c['同時件数の平均']:.1f}"
        )
    if args.cards_only:
        return
    out = {
        "固定値": cfg,
        "再現": data["再現"],
        "3規則の後半": three_rules(cfg, data, built),
        "仮想の口座": virtual_account(cfg, r27, args.carry, args.settlement),
    }
    (args.out / "risk_budget.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    result = out["3規則の後半"]
    print("合否", result["合否"], result["期間"], "後半の件数", result["後半の件数"])
    print("価格なし", result["価格のない取引"], "配る流れの取引", result["配る流れの取引"])
    for part in (result["版"], out["仮想の口座"]["版"]):
        for name, versions in part.items():
            for label, m in versions.items():
                print(
                    f"{name} {label} | 年{m['年の円']:+,.0f} 最悪日{m['最悪日の円']:,.0f} "
                    f"落ち込み{m['最大の落ち込みの円']:,.0f} t={m['日の円のHACのt値']:.2f} "
                    f"1年後{m['1年後の円_中央']:,.0f}({m['1年後の円_5%点']:,.0f}) "
                    f"半分{m['半分を割る確率']:.4f}"
                    + (
                        f" 件数{m['件数']} 平均建玉{m['平均の建玉']:,.0f} "
                        f"建玉あたり{m['建玉あたりの費用後bp']:+.2f}bp"
                        if "件数" in m
                        else ""
                    )
                )
    for key in ("組ごと", "見送りの理由", "規則ごとの年の円", "年ごとの円"):
        print(key, json.dumps(result["分解"][key], ensure_ascii=False))
    funded = {k: v for k, v in result["分解"]["流れごと"].items() if v["縮めた費用後bp"] > 0}
    print("配る流れ", json.dumps(funded, ensure_ascii=False, indent=1))
    for key in ("同時の建玉", "価格の近似"):
        print(key, json.dumps(result[key], ensure_ascii=False))
    rest = {k: v for k, v in out["仮想の口座"].items() if k != "版"}
    print(json.dumps(rest, ensure_ascii=False))


if __name__ == "__main__":
    main()
