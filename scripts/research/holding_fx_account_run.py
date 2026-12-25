# ruff: noqa: E501
# 持つ分(ETF・暗号資産の現物)と外国為替FXの口座を分ける形を、版1の固定値で測る。
# 設定: config/holding_fx_account.toml(結果を見る前に固定)。設計: docs/features/holding-plus-fx-account.md
# 入力: --data のフォルダの yahoo_aux.sqlite3、fx_trader.sqlite3(読み取り専用)、
#       results/fx_em_carry/daily.csv、results/streams/flow_settlement.csv、r29 の結果。
# 出力: results/holding_fx_account/v1.json。注文は送らない。投資の助言ではない。
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sqlite3
import sys
import tomllib
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import accumulate_sell_run as acc  # noqa: E402
import r30_one_account as r30  # noqa: E402
import stream_money_table as smt  # noqa: E402

from fx_trader.predict.accumulate_sell import lower_bound_block  # noqa: E402
from fx_trader.predict.carry_leverage import prior_sigma  # noqa: E402
from fx_trader.predict.equity_units import load_split_events, lot_units_by_day  # noqa: E402
from fx_trader.predict.holding_fx import (  # noqa: E402
    adverse_window,
    buy_and_hold,
    max_drawdown,
    month_start_indices,
    require_series,
    shortfall_summary,
)

ROOT = smt.ROOT
CAPITAL = smt.CAPITAL
DAY_MS = 86_400_000
# 読み込むと測定が変わる設定。全部の中身のハッシュを結果に残す
CONFIG_INPUTS = [
    ROOT / "config" / name
    for name in (
        "accumulate.toml",
        "scoreboard.toml",
        "equity_splits.json",
        "trend_venue.toml",
        "stream_money_table.toml",
    )
]
# DBから実際に使った行の内容のハッシュ(DB全体の更新では変わらず、使った値の修正で変わる)
USED_ROWS: dict[str, str] = {}


# {"責務": {"rows_sha": "使った行の内容のSHA256"}, "引数": {"rows": "行の列"}, "戻り値": "16進の文字列"}
def rows_sha(rows: list) -> str:
    return hashlib.sha256(repr(rows).encode("utf-8")).hexdigest()


# {"責務": {"series_rows": "日番号・寄値・引け値を、ハッシュ用の行にする"}, "引数": {"days": "日番号", "opens": "寄値", "closes": "引け値"}, "戻り値": "行の列"}
def series_rows(days: np.ndarray, opens: np.ndarray, closes: np.ndarray) -> list:
    return list(zip(days.tolist(), opens.tolist(), closes.tolist(), strict=True))


# {"責務": {"day_number": "ISOの日付を日番号にする"}, "引数": {"text": "日付"}, "戻り値": "日番号"}
def day_number(text: str) -> int:
    return (dt.date.fromisoformat(text) - smt.EPOCH).days


# {
#   "責務": {"fx_yen": "キャリー10万円と決済日100万円の、暦日ごとの費用の後の円"},
#   "処理": ["R30と同じ関数で2つの流れの割合を作り、建玉の円を掛けて足す"],
#   "引数": {"base": "R27の固定値", "fx": "版の固定値の[fx](倍率と建玉額)", "carry": "キャリーのCSV", "settle": "決済日のCSV", "key": "main か stress", "a": "最初の日番号", "b": "終わりの日番号(含まない)"},
#   "戻り値": "暦日ごとの円"
# }
def fx_yen(base: dict, fx: dict, carry: Path, settle: Path, key: str, a: int, b: int) -> np.ndarray:
    lev_c, lev_s = fx["carry_leverage"], fx["settlement_leverage"]
    # 損益の倍率と、証拠金に使う建玉額が食い違う設定は測らない
    for lev, name in ((lev_c, "carry_notional_jpy"), (lev_s, "settlement_notional_jpy")):
        if abs(lev * CAPITAL - fx[name]) > 0.5:
            raise ValueError(f"建玉の倍率と建玉額が合いません: {name} {fx[name]} 倍率{lev}")
    end = str(smt.EPOCH + dt.timedelta(days=b))
    return (
        r30.carry_series(base, carry, lev_c, key, a, b, end) * lev_c
        + r30.settlement_series(base, settle, key, a, b) * lev_s
    ) * CAPITAL


# {
#   "責務": {"exposure": "暦日ごとの必要証拠金と、当日の逆行の円を作る"},
#   "処理": [
#     "キャリーは持つ日に建玉10万円。逆行は R29 の tail(当日の負の値 − 分位×前20日の標準偏差)",
#     "決済日は建玉100万円。逆行は測れた期間の最大の割合を当てる"
#   ],
#   "引数": {"base": "R27の固定値", "cfg": "版の固定値", "carry": "キャリーのCSV", "settle": "決済日のCSV", "tail": "キャリーの分位の値", "worst": "決済日の逆行の割合(0以下)", "a": "最初の日番号", "b": "終わりの日番号"},
#   "戻り値": "(必要証拠金の円, 逆行の円)"
# }
def exposure(
    base: dict,
    cfg: dict,
    carry: Path,
    settle: Path,
    tail: float,
    worst: float,
    a: int,
    b: int,
) -> tuple[np.ndarray, np.ndarray]:
    c = base["carry"]
    d = pd.read_csv(carry)
    d = d[d["day"] < cfg["end"]]
    name = c["symbol"].split("_")[0]
    daily, held = smt.recover_held(
        d[f"{name}:always"].to_numpy(),
        d[f"{name}:filtered"].to_numpy(),
        c["old_roundtrip_bp"] / 2 / 1e4,
    )
    sigma = np.nan_to_num(prior_sigma(daily, cfg["margin"]["vol_days"]))
    number = np.array([day_number(x) for x in d["day"]], dtype=np.int64)
    holding = smt.calendar_series(number, held, a, b)
    low = smt.calendar_series(number, held * (np.minimum(daily, 0.0) - tail * sigma), a, b)
    s = pd.read_csv(settle)
    days = s["day"].to_numpy()
    days = days[(days >= a) & (days < b)]
    event = np.minimum(smt.calendar_series(days, np.ones(len(days)), a, b), 1.0)
    fx = cfg["fx"]
    notional = holding * fx["carry_notional_jpy"] + event * fx["settlement_notional_jpy"]
    adverse = low * fx["carry_notional_jpy"] + event * worst * fx["settlement_notional_jpy"]
    return notional * cfg["margin"]["margin_rate"], adverse


# {
#   "責務": {"settlement_worst": "GMOの1分足で、決済日の15分の逆行の4通貨平均の最大を測る"},
#   "処理": [
#     "測れた期間の決済日ごとに、各通貨の9:55からの15本の買値と売値の分足を読む",
#     "4通貨の全部の分がそろう時だけ通貨の平均を1回の値にし、全回の最小(最も不利)を返す"
#   ],
#   "引数": {"db": "足の保存先", "cfg": "版の固定値", "days": "決済日の日番号"},
#   "戻り値": "(最も不利な割合, 測った回数)",
#   "エラー": {"ValueError": "分足が欠けて測定不能、または対象の回が無い"}
# }
def settlement_worst(db: Path, cfg: dict, days: np.ndarray) -> tuple[float, int]:
    m = cfg["margin"]
    a, b = (day_number(x) for x in m["settlement_measured"])
    hour, minute = map(int, m["settlement_entry_local"].split(":"))
    offset = ((hour - 9) * 60 + minute) * 60_000
    minutes = m["settlement_minutes"]
    events = sorted({int(x) for x in days if a <= x < b})
    if not events:
        raise ValueError("測定不能: 測れた期間に決済日がありません")
    values: list[list[float]] = [[] for _ in events]
    used: list = []
    query = (
        "SELECT start_ms, CAST(open AS REAL), CAST(high AS REAL) FROM bars WHERE source='gmo_fx' "
        "AND symbol=? AND timeframe='1m' AND price_type=? AND start_ms>=? AND start_ms<? "
        "ORDER BY start_ms"
    )
    with closing(sqlite3.connect(f"file:{db.resolve().as_posix()}?mode=ro", uri=True)) as link:
        for pair in m["settlement_pairs"]:
            for i, day in enumerate(events):
                start = day * DAY_MS + offset
                span = (start, start + minutes * 60_000)
                bid = link.execute(query, (pair, "bid", *span)).fetchall()
                ask = link.execute(query, (pair, "ask", *span)).fetchall()
                used.append((pair, bid, ask))
                values[i].append(adverse_window(bid, ask, start, minutes))
    USED_ROWS["fx_trader.sqlite3:決済日の15分足"] = rows_sha(used)
    return min(float(np.mean(v)) for v in values), len(events)


# {
#   "責務": {"etf_leg": "指数かETFの、期間の持つ分の日の円と買えた量を返す"},
#   "処理": ["end より前の日足を読み、系列が欠けていれば停止する", "開始日以後の最初の寄りで買う。ETFは分割の調整後の単元で切り捨てる"],
#   "引数": {"cfg": "版の固定値", "data": "データのフォルダ", "kind": "long か real", "budget": "予算の円", "start": "開始の日番号", "a": "暦日の列の最初", "b": "終わり(含まない)", "cache": "読んだ日足の控え"},
#   "戻り値": "(暦日ごとの円, 買った量などの辞書)",
#   "エラー": {"ValueError": "価格の系列が欠けている"}
# }
def etf_leg(
    cfg: dict, data: Path, kind: str, budget: float, start: int, a: int, b: int, cache: dict
) -> tuple[np.ndarray, dict]:
    etf = cfg["etf"]
    symbol = etf[f"{kind}_symbol"]
    key = (symbol, a)
    if key not in cache:
        first = str(smt.EPOCH + dt.timedelta(days=a))
        dates, o, c = acc.load_yahoo_daily(data / "yahoo_aux.sqlite3", symbol, first, cfg["end"])
        loaded = np.array([day_number(x) for x in dates], dtype=np.int64)
        require_series(symbol, loaded, a, b)
        cache[key] = (loaded, o, c)
        USED_ROWS[f"yahoo_aux.sqlite3:{symbol}:{first}"] = rows_sha(series_rows(loaded, o, c))
    loaded, o, c = cache[key]
    keep = loaded >= start
    if not keep.any():
        return np.zeros(b - a), {"数量": 0.0, "代金の円": 0.0, "費用の前の円": 0.0}
    number, opens, closes = loaded[keep], o[keep], c[keep]
    jp = tomllib.loads((ROOT / "config/accumulate.toml").read_text(encoding="utf-8"))["markets"][
        "jp"
    ]
    cost = jp["fee_per_side"] + jp["spread_rate"] / 2
    step = 0.0
    if kind == "real":
        board = tomllib.loads((ROOT / "config/scoreboard.toml").read_text(encoding="utf-8"))
        lots = find_lot_overrides(board)
        splits, _ = load_split_events(ROOT / "config/equity_splits.json", cfg["end"], day_number)
        step = float(lot_units_by_day(number, 100, symbol, lots, splits.get(symbol, []), 1.0)[0])
    held = buy_and_hold(opens, closes, budget, cost, step)
    info = {
        "数量": held.units,
        "単元(調整後)": step,
        "代金の円": held.spent,
        "費用の前の円": held.gross,
        "買った日": str(smt.EPOCH + dt.timedelta(days=int(number[0]))),
    }
    return smt.calendar_series(number, held.pnl, a, b), info


# {"責務": {"find_lot_overrides": "scoreboard.toml の 1306.T の単元の上書きを探す"}, "引数": {"node": "設定の辞書"}, "戻り値": "銘柄→口数の辞書"}
def find_lot_overrides(node: dict) -> dict:
    if "lot_overrides" in node:
        return {k: float(v) for k, v in node["lot_overrides"].items()}
    for value in node.values():
        if isinstance(value, dict):
            found = find_lot_overrides(value)
            if found:
                return found
    return {}


# {
#   "責務": {"crypto_leg": "現物のBTCとETHを半分ずつ持つ日の円を返す"},
#   "引数": {"cfg": "版の固定値", "data": "データのフォルダ", "budget": "予算の円", "start": "開始の日番号", "a": "暦日の列の最初", "b": "終わり(含まない)"},
#   "戻り値": "(暦日ごとの円, 買った量などの辞書)"
# }
def crypto_leg(
    cfg: dict, data: Path, budget: float, start: int, a: int, b: int, cache: dict
) -> tuple[np.ndarray, dict]:
    venue = tomllib.loads((ROOT / "config/trend_venue.toml").read_text(encoding="utf-8"))["venue"]
    spot = venue["spot"]
    total = np.zeros(b - a)
    info: dict = {}
    c = cfg["crypto"]
    for symbol in c["symbols"]:
        if symbol not in cache:
            cache[symbol] = acc.crypto_daily(
                symbol, cfg["end"], c["day_shift_hours"] * 3_600_000, data
            )
        days, opens, closes = cache[symbol]
        inside = days >= a
        require_series(symbol, days[inside], a, b)
        USED_ROWS[f"fx_trader.sqlite3:{symbol}日足:{a}"] = rows_sha(
            series_rows(days[inside], opens[inside], closes[inside])
        )
        keep = days >= start
        if not keep.any():
            continue
        cost = (spot["taker_fee_bp"] + spot["spread_bp"][symbol] / 2) / 1e4
        held = buy_and_hold(
            opens[keep],
            closes[keep],
            budget / len(c["symbols"]),
            cost,
            spot["step_units"][symbol],
            spot["min_units"][symbol],
        )
        total += smt.calendar_series(days[keep], held.pnl, a, b)
        info[symbol] = {
            "数量": held.units,
            "代金の円": held.spent,
            "費用の前の円": held.gross,
            "買った日": str(smt.EPOCH + dt.timedelta(days=int(days[keep][0]))),
        }
    return total, info


# {"責務": {"measure": "暦日の日の円を、R30と同じ関数の指標にする"}, "引数": {"yen": "日の円", "cfg": "固定値"}, "戻り値": "指標の辞書"}
def measure(yen: np.ndarray, cfg: dict) -> dict:
    # 単元が買えない版の持つ分は全部0の列になり、分布の関数は分散0を扱えないので、0の指標を返す
    if not yen.any():
        return {
            "合計の円": 0.0,
            "年の円": 0.0,
            "最大の落ち込みの円": 0.0,
            "最悪の日の円": 0.0,
            "年の円÷最大の落ち込み": None,
            "途中で半分を割る確率": 0.0,
            "1年後の円_5%点": float(CAPITAL),
        }
    row = smt.money_row(yen / CAPITAL, 1.0, 365.0, cfg["judge"]["paths"], cfg["judge"]["seed"])
    year, fall = row["固定の建玉の年の円"], max_drawdown(yen)
    return {
        "合計の円": float(yen.sum()),
        "年の円": year,
        "最大の落ち込みの円": fall,
        "最悪の日の円": row["固定の建玉の最悪日の円"],
        "年の円÷最大の落ち込み": year / fall if fall > 0 else None,
        "途中で半分を割る確率": row["分布"]["途中で半分を割る確率"],
        "1年後の円_5%点": row["分布"]["1年後の円_5%点"],
    }


# {
#   "責務": {"gates": "固定した4条件を判定する"},
#   "引数": {"periods": "期間ごとの{維持率の最小, 主:{A,B}, 辛い:{A,B}, 効率:{A,B}, 半分}の列", "long": "G3に使う期間", "max_half": "半分を割る確率の上限"},
#   "戻り値": "G1〜G4の真偽の辞書"
# }
def gates(periods: list[dict], long: dict, max_half: float) -> dict:
    return {
        "G1": all(p["維持率の最小"] >= 1.0 for p in periods),
        "G2": all(p[k]["B"] > p[k]["A"] for p in periods for k in ("主", "辛い")),
        "G3": long["効率"]["B"] >= long["効率"]["A"],
        "G4": all(p["半分"] < max_half for p in periods),
    }


# {
#   "責務": {"evaluate": "1つの版を1つの期間で測り、Aと比べる"},
#   "引数": {"cfg": "版の固定値", "base": "R27の固定値", "args": "入力の場所", "version": "[持つ分, FX, 種類]", "period": "期間の名前", "tail": "キャリーの分位", "worst": "決済日の逆行", "cache": "暗号資産の日足の控え"},
#   "戻り値": "期間の結果の辞書"
# }
def evaluate(
    cfg: dict,
    base: dict,
    args: argparse.Namespace,
    version: list,
    period: str,
    tail: float,
    worst: float,
    cache: dict,
) -> dict:
    budget, capital, kind = version
    a, b = (day_number(x) for x in cfg["periods"][period])
    starts = month_start_indices(a, b)

    def leg(start: int) -> tuple[np.ndarray, dict]:
        if kind == "crypto":
            return crypto_leg(cfg, args.data, budget, start, a, b, cache)
        kind_name = "long" if period == "etf_long" else "real"
        return etf_leg(cfg, args.data, kind_name, budget, start, a, b, cache)

    held, info = leg(a)
    required, adverse = exposure(base, cfg, args.carry, args.settlement, tail, worst, a, b)
    out: dict = {"期間": cfg["periods"][period], "持つ分": info, "版": {}}
    a_capital = cfg["versions"]["A"][1]
    for key in ("main", "stress"):
        fx = fx_yen(base, cfg["fx"], args.carry, args.settlement, key, a, b)
        total = fx + held
        out["版"][key] = {
            "A": measure(fx, cfg),
            "B": measure(total, cfg),
            "持つ分だけ": measure(held, cfg),
            "維持率_A": shortfall_summary(fx, adverse, required, a_capital, starts),
            "維持率_B": shortfall_summary(fx, adverse, required, capital, starts),
            "FXだけと持つ分の落ち込みの和": max_drawdown(fx) + max_drawdown(held),
        }
    totals = [float(leg(a + s)[0].sum()) for s in starts]
    out["開始日ごとの持つ分の円"] = {
        "開始日の数": len(totals),
        "最小": min(totals),
        "中央": float(np.median(totals)),
        "負の割合": float(np.mean(np.array(totals) < 0)),
    }
    ic = cfg["interval"]
    out["B−Aの日の平均の区間"] = lower_bound_block(
        held, ic["block_days"], ic["bootstrap_n"], ic["bootstrap_seed"], ic["alpha"] / 2
    )
    m, s = out["版"]["main"], out["版"]["stress"]
    out["判定の値"] = {
        "維持率の最小": min(m["維持率_B"]["最小の維持率"], s["維持率_B"]["最小の維持率"]),
        "主": {k: m[k]["合計の円"] for k in "AB"},
        "辛い": {k: s[k]["合計の円"] for k in "AB"},
        "効率": {k: m[k]["年の円÷最大の落ち込み"] for k in "AB"},
        "半分": m["B"]["途中で半分を割る確率"],
    }
    return out


# {
#   "責務": {"main": "R30の再現を確かめてから、全部の版を測って書く"},
#   "引数": [],
#   "戻り値": [],
#   "副作用": {"ファイル": "--out を書く"},
#   "エラー": ["R30の年の円を再現できない時(AssertionError)"]
# }
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--carry", type=Path, default=ROOT / "results/fx_em_carry/daily.csv")
    ap.add_argument("--settlement", type=Path, default=ROOT / "results/streams/flow_settlement.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "results/holding_fx_account/v1.json")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cfg_path = ROOT / "config/holding_fx_account.toml"
    cfg = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
    base = tomllib.loads((ROOT / "config/stream_money_table.toml").read_text(encoding="utf-8"))

    a, b = day_number(cfg["reproduce_after"]), day_number(cfg["end"])
    again = smt.money_row(
        fx_yen(base, cfg["fx"], args.carry, args.settlement, "main", a, b) / CAPITAL,
        1.0,
        365.0,
        cfg["judge"]["paths"],
        cfg["judge"]["seed"],
    )["固定の建玉の年の円"]
    if abs(again - cfg["reproduce_year_jpy"]) > cfg["reproduce_tolerance_jpy"]:
        raise AssertionError(f"R30の年の円を再現できません: {again:.0f}")

    tail_file = ROOT / cfg["margin"]["carry_tail_file"]
    tail = json.loads(tail_file.read_text(encoding="utf-8"))["日の中の逆行"][
        "超えた分÷前20日の標準偏差の分位"
    ][cfg["margin"]["carry_tail_quantile"]]
    events = pd.read_csv(args.settlement)["day"].to_numpy()
    events = events[events < b]
    worst, count = settlement_worst(args.data / "fx_trader.sqlite3", cfg, events)

    cache: dict = {}
    out: dict = {
        "固定値": cfg,
        "固定値のSHA256": hashlib.sha256(cfg_path.read_bytes()).hexdigest(),
        "入力のSHA256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (args.carry, args.settlement, tail_file, *CONFIG_INPUTS)
        },
        "R30の再現の年の円": again,
        "逆行": {
            "キャリーの分位の値": tail,
            "決済日の最も不利な割合": worst,
            "決済日の測った回数": count,
            "決済日の欠けた分足の数": 0,
        },
        "版": {},
    }
    for name, version in cfg["versions"].items():
        if name in ("A", "judged"):
            continue
        periods = ["crypto"] if version[2] == "crypto" else ["etf_long", "etf_real"]
        results = {p: evaluate(cfg, base, args, version, p, tail, worst, cache) for p in periods}
        values = [results[p]["判定の値"] for p in periods]
        passed = gates(values, values[0], cfg["judge"]["max_half_prob"])
        out["版"][name] = {
            "期間": results,
            "条件": passed,
            "合否に使う": name in cfg["versions"]["judged"],
            "通過": all(passed.values()),
        }
    out["入力のSHA256"] |= USED_ROWS
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out["逆行"], ensure_ascii=False))
    for name, v in out["版"].items():
        print(f"{name} 条件 {v['条件']} 通過 {v['通過']}")
        for p, r in v["期間"].items():
            m, s = r["版"]["main"], r["版"]["stress"]
            print(f" [{p}] 持つ分 {r['持つ分']}")
            for k, label in (("A", "A"), ("B", name), ("持つ分だけ", "持つ分")):
                x = m[k]
                print(
                    f"  {label}: 合計{x['合計の円']:+,.0f} 年{x['年の円']:+,.0f} "
                    f"落込{x['最大の落ち込みの円']:,.0f} 最悪日{x['最悪の日の円']:,.0f} "
                    f"効率{x['年の円÷最大の落ち込み'] or 0:.2f} 半分{x['途中で半分を割る確率']:.4f} "
                    f"(辛い合計{s[k]['合計の円']:+,.0f} 年{s[k]['年の円']:+,.0f})"
                )
            print(f"  維持率 主{m['維持率_B']} 辛{s['維持率_B']['最小の維持率']:.2f}")
            print(f"  維持率A {m['維持率_A']}")
            print(f"  区間 {r['B−Aの日の平均の区間']} 開始日ごと {r['開始日ごとの持つ分の円']}")


if __name__ == "__main__":
    main()
