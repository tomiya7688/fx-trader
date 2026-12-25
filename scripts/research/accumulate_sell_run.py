# 時間で定額を積み立てて、上がった時に売る方式を、保存データで測る。
# config/accumulate.toml の事前登録どおりに合否を付ける(版1)。
# 入力: --data で指定したデータの框の fx_trader.sqlite3（gmo_crypto の1分足。読み取り専用）、
#       yahoo_aux.sqlite3（yahoo_1d の日足）、
#       external.sqlite3（FRED の為替。読み取り専用）、config/gmo_symbols.toml、
#       config/accumulate.toml、config/spread_profile_gmo_fx.toml
# 出力: results/accumulate/v2.json（市場ごとの全版の表、比べる相手との差の区間、合否、分割の検査）
# 使い方: python scripts/research/accumulate_sell_run.py --data <データの框> [--out 出力先]
from __future__ import annotations

import argparse
import datetime as dt
import json
import sqlite3
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "research"))

from equity_daily_run import load_daily as load_yahoo_daily  # noqa: E402
from fx_trader.predict.equity_units import (  # noqa: E402
    load_split_events,
    load_unit_factors,
    min_unit_by_day,
)
from fx_trader.predict.accumulate_sell import (  # noqa: E402
    asof_value,
    contribution_days,
    convert_to_jpy,
    day_index_with_shift,
    lower_bound_block,
    max_drawdown_jpy,
    simulate_symbol,
    total_on_axis,
    variant_label,
)

CONFIG = REPO / "config" / "accumulate.toml"
OUT = REPO / "results" / "accumulate" / "v2.json"
_EPOCH = dt.date(1970, 1, 1)
_DAY_MS = 86_400_000


# {
#   "責務": {"to_day_number": "ISOの日付を、1970-01-01からの日番号にする"},
#   "引数": {"text": "YYYY-MM-DD"},
#   "戻り値": {"n": "日番号"}
# }
def to_day_number(text: str) -> int:
    return (dt.date.fromisoformat(text) - _EPOCH).days


# {
#   "責務": {"crypto_daily": "GMOの1分足（約定）を日本時間7時境の日足にする。end より前の日だけ"},
#   "処理": ["gmo_crypto の trade の1分足を end の前まで読む",
#     "(時刻+2時間)を1日の長さで割って日の番号にし、始値・高値・安値・終値を取る"],
#   "引数": {"symbol": "GMOの銘柄（例 BTC_JPY）", "end": "読む最後の日の次の日（YYYY-MM-DD）",
#     "shift_ms": "日の境をずらす量（ミリ秒、設定の crypto_day_shift_hours）",
#     "data": "データの框（--data で指定）"},
#   "戻り値": {"days": "日の番号", "opens": "寄値", "closes": "終値"}
# }
def crypto_daily(
    symbol: str, end: str, shift_ms: int, data: Path
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cut = to_day_number(end) * _DAY_MS - shift_ms
    con = sqlite3.connect(f"file:{data / 'fx_trader.sqlite3'}?mode=ro", uri=True, timeout=60)
    try:
        df = pd.read_sql(
            "select start_ms t, cast(open as real) o, cast(close as real) c from bars "
            "where source='gmo_crypto' and symbol=? and timeframe='1m' and price_type='trade' "
            "and start_ms<? order by start_ms",
            con,
            params=(symbol, cut),
        )
    finally:
        con.close()
    if df.empty:
        return np.array([], dtype=np.int64), np.array([]), np.array([])
    g = df.groupby((df["t"] + shift_ms) // _DAY_MS)
    out = g.agg(o=("o", "first"), c=("c", "last"))
    return out.index.to_numpy(dtype=np.int64), out["o"].to_numpy(float), out["c"].to_numpy(float)


# {
#   "責務": {"fred_series": "FREDの系列を、日付の文字列と値の対応で返す"},
#   "処理": ["external.sqlite3 の fred の系列を end より前だけ読む"],
#   "引数": {"series_id": "系列名（例 DEXJPUS）", "end": "読む最後の日の次の日", "data": "データの框（--data）"},
#   "戻り値": {"days": "日の番号（昇順）", "values": "値（欠損は除く）"}
# }
def fred_series(series_id: str, end: str, data: Path) -> tuple[np.ndarray, np.ndarray]:
    con = sqlite3.connect(f"file:{data / 'external.sqlite3'}?mode=ro", uri=True, timeout=60)
    try:
        rows = con.execute(
            "select date, value from series where source='fred' and series_id=? "
            "and date<? order by date",
            (series_id, end),
        ).fetchall()
    finally:
        con.close()
    days = np.array([to_day_number(r[0]) for r in rows], dtype=np.int64)
    return days, np.array([float(r[1]) for r in rows])


# {
#   "責務": {"yahoo_daily": "yahoo_1d の日足（始値・終値）を日の番号の配列で返す"},
#   "処理": ["equity_daily_run.load_daily で end より前を読み、日付を日の番号にする"],
#   "引数": {"symbol": "銘柄", "end": "読む最後の日の次の日", "data": "データの框（--data）"},
#   "戻り値": {"days": "日の番号", "opens": "寄値", "closes": "終値"}
# }
def yahoo_daily(symbol: str, end: str, data: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    days, opens, closes = load_yahoo_daily(data / "yahoo_aux.sqlite3", symbol, "1990-01-01", end)
    return (
        np.array([to_day_number(d) for d in days], dtype=np.int64),
        np.asarray(opens, float),
        np.asarray(closes, float),
    )


# {
#   "責務": {"split_check":
#     "日足の終値の前日比が3倍超または1/3未満の日を数え、分割が調整済みかの材料にする"},
#   "処理": ["前日比を求め、閾値を超える日を集める"],
#   "引数": {"days": "日の番号", "closes": "終値"},
#   "戻り値": {"jumps": "閾値を超えた日（ISO）と前日比の一覧"}
# }
def split_check(days: np.ndarray, closes: np.ndarray) -> list[dict]:
    if len(closes) < 2:
        return []
    ratio = closes[1:] / closes[:-1]
    bad = np.flatnonzero((ratio > 3.0) | (ratio < 1.0 / 3.0))
    return [
        {
            "日": str(_EPOCH + dt.timedelta(days=int(days[i + 1]))),
            "前日比": round(float(ratio[i]), 4),
        }
        for i in bad
    ]


# {
#   "責務": {"load_config": "事前登録の設定を読む"},
#   "処理": ["config/accumulate.toml と config/gmo_symbols.toml と
#     config/spread_profile_gmo_fx.toml を読む"],
#   "引数": {},
#   "戻り値": {"cfg":
#     "設定の辞書（acc: accumulate.toml, gmo_min: 最小数量, fx_spread: 価格差の表）"}
# }
def load_config() -> dict:
    acc = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
    gmo = tomllib.loads((REPO / "config" / "gmo_symbols.toml").read_text(encoding="utf-8"))
    fx_spread = tomllib.loads(
        (REPO / "config" / "spread_profile_gmo_fx.toml").read_text(encoding="utf-8")
    )
    return {"acc": acc, "gmo_min": gmo["min_units"], "fx_spread": fx_spread}


# {
#   "責務": {"build_markets": "4つの市場の銘柄を、円建ての日足と片道の費用・最小数量の表にする"},
#   "処理": [
#     "暗号資産: GMOの1分足から日足を作り（日の境は設定の時差）、片道の費用は手数料＋価格差の半分、
#     最小数量は現物の表か gmo_symbols の値",
#     "株・ETF: yahoo_1d。米国は寄値を前日までのDEXJPUS、終値を当日のDEXJPUSで円に直し、
#     換算できない日を落とす。片道の費用は手数料＋為替＋価格差の半分。
#     換算後に空になった銘柄は理由を付けて除外する",
#     "為替: FREDの日次（始値が無いので終値で代用）。円建ての価格と、
#     片道の費用（手数料＋平均の価格差の半分）",
#     "市場ごとの銘柄の一覧と、除外の理由を記録する"
#   ],
#   "引数": {"cfg": "load_config の結果", "data": "データの框（--data。crypto_daily・fred_series・yahoo_daily に渡す）"},
#   "戻り値": {"markets":
#     "市場名 → {series: 銘柄 → {days, opens, closes, cost, unit, unit_by_day, splits_used, unit_unresolved}, excluded, split}"}
# }
def build_markets(cfg: dict, data: Path) -> dict:
    acc = cfg["acc"]
    end = acc["end"]
    shift_ms = int(round(acc["crypto_day_shift_hours"] * 3_600_000))
    markets: dict[str, dict] = {}
    # 暗号資産
    cr = acc["markets"]["crypto"]
    spot_min = cr["min_units"]
    spot_spread = cr["spread_bp"]
    fee_c = cr["fee_per_side_bp"]
    asm = cr["assumed_spread_bp"]
    series, excl = {}, dict(cr["excluded"])
    for sym in cr["symbols"]:
        days, o, c = crypto_daily(sym, end, shift_ms, data)
        if len(days) == 0:
            excl[sym] = "2026-08-28までの保存データが無い"
            continue
        spread = spot_spread.get(sym, asm)
        unit = spot_min.get(sym, cfg["gmo_min"].get(sym.split("_")[0]))
        series[sym] = {
            "days": days,
            "opens": o,
            "closes": c,
            "cost": (fee_c + spread / 2.0) / 1e4,
            "unit": float(unit),
            "spread_assumed": sym not in spot_spread,
        }
    markets["crypto"] = {"series": series, "excluded": excl}
    # 株・ETF（日本）と米国（ドル建てを円に直す）
    usd_d, usd_v = fred_series("DEXJPUS", end, data)
    # 分割の表(取得の日に保存)。end より前の分割だけを読む。保留期間に分割がある銘柄は未確認になる
    split_events, split_unresolved = load_split_events(
        REPO / "config" / "equity_splits.json", end, to_day_number
    )
    unit_factors = load_unit_factors(REPO / "config" / "equity_splits.json")
    for key in ("jp", "us"):
        mk = acc["markets"][key]
        series, excl = {}, dict(mk["excluded"])
        for sym in mk["symbols"]:
            days, o, c = yahoo_daily(sym, end, data)
            if len(days) == 0:
                excl[sym] = "2026-08-28までの保存データが無い"
                continue
            if key == "us":
                days, o, c = convert_to_jpy(days, o, c, usd_d, usd_v)
                if len(days) == 0:
                    excl[sym] = "円換算に使えるDEXJPUSが無い（寄りの前に分かる値が無い）"
                    continue
            cost = mk["fee_per_side"] + mk["fx_per_side"] + mk["spread_rate"] / 2.0
            unit_base = float(mk["unit"])
            sym_splits = split_events.get(sym, [])
            series[sym] = {
                "days": days,
                "opens": o,
                "closes": c,
                "cost": cost,
                "unit": unit_base,
                # 分割の前の日は、調整後の株数で比の分だけ多い（1株＝実際の1株）
                "unit_by_day": min_unit_by_day(
                    days, unit_base, sym_splits, unit_factors.get(sym, 1.0)
                ),
                "splits_used": [(str(_EPOCH + dt.timedelta(days=d)), r) for d, r in sym_splits],
                "unit_unresolved": sym in split_unresolved,
                "split": split_check(days, c),
            }
        markets[key] = {"series": series, "excluded": excl}
    # 為替（円建て）: USD_JPY、EUR_JPY、GBP_JPY
    fx = acc["markets"]["fx"]
    eu_d, eu_v = fred_series("DEXUSEU", end, data)
    gb_d, gb_v = fred_series("DEXUSUK", end, data)
    spread_tab = cfg["fx_spread"]
    series, excl = {}, dict(fx["excluded"])
    pairs = {
        "USD_JPY": (usd_d, usd_v),
        "EUR_JPY": _join(eu_d, eu_v, usd_d, usd_v),
        "GBP_JPY": _join(gb_d, gb_v, usd_d, usd_v),
    }
    for sym in fx["symbols"]:
        days, price = pairs[sym]
        if len(days) == 0:
            excl[sym] = "保存データが無い"
            continue
        spread_mean = float(np.mean(spread_tab[sym]["median_bp"]))
        cost = (fx["fee_bp"] + spread_mean / 2.0) / 1e4
        series[sym] = {
            "days": days,
            "opens": price.copy(),
            "closes": price.copy(),
            "cost": cost,
            "unit": float(fx["unit"]),
        }
    markets["fx"] = {"series": series, "excluded": excl}
    return markets


# {
#   "責務": {"_join": "2つの日次系列の共通の日だけを、値の積（円建て）として返す"},
#   "処理": ["日の番号の共通部分を取り、それぞれの値を掛ける"],
#   "引数": {"d1": "系列1の日", "v1": "系列1の値", "d2": "系列2の日", "v2": "系列2の値"},
#   "戻り値": {"days": "共通の日", "prod": "値の積"}
# }
def _join(
    d1: np.ndarray, v1: np.ndarray, d2: np.ndarray, v2: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    common = np.intersect1d(d1, d2)
    a = v1[np.searchsorted(d1, common)]
    b = v2[np.searchsorted(d2, common)]
    return common, a * b


# {
#   "責務": {"run_variants":
#     "1市場の全版（積立ての頻度×目標×損切り、比べる相手2つ）を、
#     銘柄ごとに模擬して市場の合計にまとめる"},
#   "処理": [
#     "市場の枠 = 元手 ÷ 銘柄数。銘柄ごとに、積立ての日の数で枠を等分した額を入金する",
#     "一括（初日に枠を全部入金）、頻度ごとの積立てのみ（売らない）、
#     頻度×目標×損切りの16版を銘柄ごとに模擬する",
#     "日の損益を市場の日の軸（和集合）に足し合わせ、
#     円の指標（費用の後の合計、実現、最大の下落、暦年、銘柄）を作る"
#   ],
#   "引数": {"name": "市場名", "market": "build_markets の市場", "capital": "市場の元手（円）",
#     "sweep": "設定の freqs・targets・stops（格子）"},
#   "戻り値": {"res": "版の名前 → 指標の辞書と市場の日の損益（pnl）"}
# }
def run_variants(name: str, market: dict, capital: float, sweep: dict) -> dict:
    series = market["series"]
    symbols = list(series)
    if not symbols:
        return {}
    slot = capital / len(symbols)
    axis = np.unique(np.concatenate([series[s]["days"] for s in symbols]))
    specs: dict[str, dict] = {"一括で持つ": {"freq": None, "target": None, "stop": None}}
    for f in sweep["freqs"]:
        specs[f"積立てのみ・{f}"] = {"freq": f, "target": None, "stop": None}
        for t in sweep["targets"]:
            for st in sweep["stops"]:
                stop = None if st == 0.0 else st
                specs[variant_label(f, t, stop)] = {"freq": f, "target": t, "stop": stop}
    out: dict[str, dict] = {}
    for label, sp in specs.items():
        runs = []
        per_symbol: dict[str, float] = {}
        totals = {
            "invested": 0.0,
            "final": 0.0,
            "realized": 0.0,
            "buys": 0,
            "buy_failed": 0,
            "sells": 0,
            "skips": 0,
            "starved": 0,
            "active": 0,
        }
        for sym in symbols:
            s = series[sym]
            days = s["days"]
            if sp["freq"] is None:
                cidx = np.array([0], dtype=np.int64)
                amount = slot
            else:
                cidx = contribution_days(days, sp["freq"])
                amount = slot / len(cidx)
            run = simulate_symbol(
                days,
                s["opens"],
                s["closes"],
                slot=slot,
                cost=s["cost"],
                unit=s.get("unit_by_day", s["unit"]),
                contrib_idx=cidx,
                amount=amount,
                target=sp["target"],
                stop=sp["stop"],
            )
            runs.append((days, run))
            per_symbol[sym] = run.final_value - run.invested
            totals["invested"] += run.invested
            totals["final"] += run.final_value
            totals["realized"] += run.realized
            totals["buys"] += run.buys
            totals["buy_failed"] += run.buy_failed
            totals["sells"] += run.sells
            totals["skips"] += run.sell_day_skips
            first = int(np.argmax(run.contrib > 0)) if run.invested > 0 else len(days)
            totals["starved"] += int(run.starved[first:].sum())
            totals["active"] += int(len(days) - first)
        pnl = total_on_axis(axis, runs)
        years = np.array([(_EPOCH + dt.timedelta(days=int(d))).year for d in axis])
        by_year = {int(y): float(pnl[years == y].sum()) for y in np.unique(years)}
        net = totals["final"] - totals["invested"]
        out[label] = {
            "spec": sp,
            "費用の後の円": net,
            "実現した円": totals["realized"],
            "含み損益の円": net - totals["realized"],
            "最大の下落（円）": max_drawdown_jpy(pnl),
            "投入の合計（円）": totals["invested"],
            "買付回数": totals["buys"],
            "買えなかった回": totals["buy_failed"],
            "全部売った回数": totals["sells"],
            "売った日と重なり買わなかった回": totals["skips"],
            "資金が使い切りの日の割合": (totals["starved"] / totals["active"])
            if totals["active"]
            else float("nan"),
            "暦年ごとの円": by_year,
            "銘柄ごとの円": per_symbol,
            "_pnl": pnl,
        }
    return out


# {
#   "責務": {"judge_market":
#     "1市場の版ごとに、比べる相手（同じ積立ての売らない版と、一括で持つ版）との差の下限で
#     合否を付ける"},
#   "処理": [
#     "売る版（頻度×目標×損切りの16版）ごとに、比べる相手2つとの日の損益の差を取る",
#     "20日ブロックの再標本で、差の平均の片側の下限を求める
#     （Bonferroni: 市場ごと 16×2 = 32 で割る）",
#     "両方の下限が0より大きい版だけを合格とする"
#   ],
#   "引数": {"res": "run_variants の結果", "measure": "[measure] の設定"},
#   "戻り値": {"verdicts": "版の名前 → {比べる相手ごとの平均と下限, 合否}"}
# }
def judge_market(res: dict, measure: dict) -> dict:
    m = measure["sell_versions"] * measure["comparisons"]
    alpha_adj = measure["alpha"] / m
    verdicts: dict[str, dict] = {}
    for label, r in res.items():
        if r["spec"]["target"] is None:
            continue
        r_freq = r["spec"]["freq"]
        cmp = {}
        for base in (f"積立てのみ・{r_freq}", "一括で持つ"):
            diff = r["_pnl"] - res[base]["_pnl"]
            bi = lower_bound_block(
                diff,
                measure["block_days"],
                measure["bootstrap_n"],
                measure["bootstrap_seed"],
                alpha_adj,
            )
            cmp[base] = {"平均の差（円/日）": bi["mean"], "下限": bi["lower"]}
        verdicts[label] = {
            "比べる相手": cmp,
            "合格": all(v["下限"] > 0 for v in cmp.values()),
            "Bonferroni後の片側水準": alpha_adj,
        }
    return verdicts


# {
#   "責務": {"main": "事前登録の設定で4市場を測り、結果のJSONを書く"},
#   "処理": [
#     "設定の格子（頻度×目標×損切り）の件数が sell_versions と一致するかを確かめる",
#     "市場ごとに元手を入れて全版を走らせ、合否を付け、JSONにする（日の損益の配列は除く）",
#     "価格の範囲（配当を含まない）と、株・ETFの1株単位の確認状態を記録する"
#   ],
#   "引数": {"argv": "コマンドライン引数（--data データの框、--out 出力先）"},
#   "戻り値": {"code": "0 は正常終了"},
#   "エラー": ["格子の件数が sell_versions と違う時は ValueError"]
# }
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="fx_trader.sqlite3 などの框")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    cfg = load_config()
    acc = cfg["acc"]
    sweep = {"freqs": acc["freqs"], "targets": acc["targets"], "stops": acc["stops"]}
    n_versions = len(sweep["freqs"]) * len(sweep["targets"]) * len(sweep["stops"])
    if n_versions != acc["measure"]["sell_versions"]:
        raise ValueError(
            f"sell_versions({acc['measure']['sell_versions']}) が設定の格子({n_versions})と違います"
        )
    markets = build_markets(cfg, args.data)
    report: dict = {
        "version": acc["version"],
        "registered": acc["registered"],
        "end": acc["end"],
        "価格の範囲": "価格のみ。配当・分配金は含まない（株・ETFも同じ）",
        "markets": {},
    }
    for name, mk in markets.items():
        res = run_variants(name, mk, acc["capital_jpy"], sweep)
        verdicts = judge_market(res, acc["measure"]) if res else {}
        report["markets"][name] = {
            "単位の確認": (
                "分割の前の日は、分割の比で最小数量を直す（config/equity_splits.json。出典と取得日はそのファイル）。"
                f"未確認の銘柄: {[s for s, v in mk['series'].items() if v.get('unit_unresolved')]}"
                if name in ("jp", "us")
                else "該当（暗号資産・為替は最小数量の表の値）"
            ),
            "銘柄": {
                s: {
                    "始め": str(_EPOCH + dt.timedelta(days=int(v["days"][0]))),
                    "終わり": str(_EPOCH + dt.timedelta(days=int(v["days"][-1]))),
                    "日数": int(len(v["days"])),
                    "往復の費用（割合）": 2 * v["cost"],
                    "最小数量": v["unit"],
                    "仮定の価格差": bool(v.get("spread_assumed", False)),
                    "分割の疑い": v.get("split", []),
                    "使った分割（日, 比）": v.get("splits_used", []),
                    "単位が未確認": bool(v.get("unit_unresolved", False)),
                }
                for s, v in mk["series"].items()
            },
            "除外": mk["excluded"],
            "版": {k: {kk: vv for kk, vv in v.items() if kk != "_pnl"} for k, v in res.items()},
            "合否": verdicts,
        }
        print(
            f"{name}: 銘柄{len(mk['series'])} 版{len(res)} "
            f"合格{sum(v['合格'] for v in verdicts.values())}"
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=float), encoding="utf-8"
    )
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
