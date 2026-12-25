# 暗号資産の現物で、安い時に買って上がったら売る（長く持つ）方式を、保存データで測る。
# config/dipbuy_hold.toml の事前登録どおりに合否を付ける（版1）。
# 入力: data/ の fx_trader.sqlite3（既定はリポジトリ直下。--data で指定可）（gmo_crypto の1分足。読み取り専用）、
#       config/dipbuy_hold.toml、config/gmo_symbols.toml
# 出力: results/dipbuy_hold/v1.json（8版の表、比べる相手との差の区間、合否、開始日ごとの窓の集計）
# 使い方: python scripts/research/dipbuy_hold_run.py [--out 出力先]
# 注意: CPUは1コアに抑える（OMP・MKL・OpenBLAS のスレッド数を1にする）。
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse  # noqa: E402
import datetime as dt  # noqa: E402
import json  # noqa: E402
import sqlite3  # noqa: E402
import sys  # noqa: E402
import tomllib  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from fx_trader.predict.accumulate_sell import (  # noqa: E402
    contribution_days,
    lower_bound_block,
    max_drawdown_jpy,
    simulate_symbol,
    total_on_axis,
)
from fx_trader.predict.dipbuy_hold import (  # noqa: E402
    daily_from_minutes,
    dip_signal,
    simulate_dipbuy,
)

# 既定はリポジトリ直下の data（相対）。別の場所は --data で指定する
DATA_DEFAULT = REPO / "data"
DATA = DATA_DEFAULT
CONFIG = REPO / "config" / "dipbuy_hold.toml"
GMO_CONFIG = REPO / "config" / "gmo_symbols.toml"
OUT = REPO / "results" / "dipbuy_hold" / "v2.json"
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
#   "責務": {"load_config": "事前登録の設定と、GMOの最小数量の表を読む"},
#   "処理": ["config/dipbuy_hold.toml と config/gmo_symbols.toml を読む"],
#   "引数": {},
#   "戻り値": {"cfg": "設定の辞書（dip: 事前登録, gmo_min: 最小数量の表）"}
# }
def load_config() -> dict:
    dip = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
    gmo = tomllib.loads(GMO_CONFIG.read_text(encoding="utf-8"))
    return {"dip": dip, "gmo_min": gmo["min_units"]}


# {
#   "責務": {"crypto_ohlc": "GMOの1分足（約定）を、日本時間7時境の日足（寄・高・安・終）にする。end より前の日だけ"},
#   "処理": [
#     "gmo_crypto の trade の1分足を、end の前（日の境の位置まで）読む",
#     "daily_from_minutes で日足にする（寄値は最初、高値は最大、終値は最後）"
#   ],
#   "引数": {"symbol": "GMOの銘柄（例 BTC_JPY）", "end": "読む最後の日の次の日（YYYY-MM-DD）",
#     "shift_ms": "日の境をずらす量（ミリ秒）"},
#   "戻り値": {"days": "日の番号", "opens": "寄値", "highs": "高値", "closes": "終値"}
# }
def crypto_ohlc(symbol: str, end: str, shift_ms: int):
    cut = to_day_number(end) * _DAY_MS - shift_ms
    con = sqlite3.connect(f"file:{DATA / 'fx_trader.sqlite3'}?mode=ro", uri=True, timeout=60)
    try:
        df = pd.read_sql(
            "select start_ms t, cast(open as real) o, cast(high as real) h, cast(close as real) c, "
            "cast(volume as real) v "
            "from bars where source='gmo_crypto' and symbol=? and timeframe='1m' "
            "and price_type='trade' and start_ms<? order by start_ms",
            con,
            params=(symbol, cut),
        )
    finally:
        con.close()
    if df.empty:
        empty = np.array([], dtype=float)
        return np.array([], dtype=np.int64), empty, empty, empty, {}
    # 現物の足の欠けと出来高の薄さ（報告のみ。判定の規則は変えない）
    day_of = (df["t"].to_numpy(np.int64) + shift_ms) // _DAY_MS
    bars_per_day = pd.Series(day_of).value_counts()
    vol_per_day = pd.Series(df["v"].to_numpy(float)).groupby(day_of).sum()
    ndays = int(day_of.max() - day_of.min() + 1)
    med_vol = float(vol_per_day.median())
    stats = {
        "1分足の充足率": float(len(df) / (ndays * 1440)),
        "1分足が90%未満の日（日数）": int((bars_per_day < 1440 * 0.9).sum()),
        "出来高の中央値（日・基礎通貨）": med_vol,
        "出来高が中央値の10%未満の日（日数）": int((vol_per_day < 0.1 * med_vol).sum()),
    }
    days, o, h, c = daily_from_minutes(
        df["t"].to_numpy(np.int64),
        df["o"].to_numpy(float),
        df["h"].to_numpy(float),
        df["c"].to_numpy(float),
        shift_ms,
    )
    return days, o, h, c, stats


# {
#   "責務": {"build_series": "暗号資産の銘柄ごとに、日足・片道の費用・最小数量を作る"},
#   "処理": [
#     "設定の銘柄を読み、保存データが無い銘柄は理由を付けて除外する",
#     "片道の費用 = 手数料＋価格差の半分（BTC・ETHは実測、他は仮定）。最小数量は現物の表か gmo_symbols の値"
#   ],
#   "引数": {"cfg": "load_config の結果"},
#   "戻り値": {"series": "銘柄 → {days, opens, highs, closes, cost, unit}", "excluded": "除外の理由"}
# }
def build_series(cfg: dict) -> tuple[dict, dict]:
    dip = cfg["dip"]
    end = dip["end"]
    shift_ms = int(round(dip["crypto_day_shift_hours"] * 3_600_000))
    mk = dip["markets"]["crypto"]
    excluded = dict(mk["excluded"])
    series: dict[str, dict] = {}
    for sym in mk["symbols"]:
        days, o, h, c, stats = crypto_ohlc(sym, end, shift_ms)
        if len(days) == 0:
            excluded[sym] = "2026-08-28までの保存データが無い"
            continue
        spread = mk["spread_bp"].get(sym, mk["assumed_spread_bp"])
        unit = mk["min_units"].get(sym, cfg["gmo_min"].get(sym.split("_")[0]))
        series[sym] = {
            "days": days,
            "opens": o,
            "highs": h,
            "closes": c,
            "cost": (mk["fee_per_side_bp"] + spread / 2.0) / 1e4,
            "unit": float(unit),
            "spread_assumed": sym not in mk["spread_bp"],
            "coverage": stats,
        }
    return series, excluded


# {
#   "責務": {"signal_table": "設定の直近の日数（N）と下落の幅（D）の組ごとに、銘柄の条件成立の日を作る"},
#   "処理": ["N と D の組ごとに、銘柄の dip_signal を求める（銘柄の日足ごと）"],
#   "引数": {"series": "build_series の銘柄の表", "lookbacks": "N の一覧", "drops": "D の一覧"},
#   "戻り値": {"table": "(N, D) → 銘柄 → 条件成立の配列"}
# }
def signal_table(series: dict, lookbacks: list[int], drops: list[float]) -> dict:
    table: dict = {}
    for n in lookbacks:
        for d in drops:
            table[(n, d)] = {
                sym: dip_signal(s["days"], s["highs"], s["closes"], n, d)
                for sym, s in series.items()
            }
    return table


# {
#   "責務": {"run_full": "全期間で、8版と比べる相手（一括・積立てのみ月次）を、市場の日の軸に足して作る"},
#   "処理": [
#     "枠 = 元手 ÷ 銘柄数。銘柄ごとに、押しの版を全期間で模擬し、日の損益を市場の日の軸（和集合）に足す",
#     "比べる相手: 一括（初日に枠の全額）、積立てのみ・monthly（積立ての回数で等分、売らない）",
#     "版ごとに費用の後の円、実現、含み、最大の下落、暦年、銘柄、件数、投入の割合を作る"
#   ],
#   "引数": {"series": "build_series の表", "table": "signal_table の結果", "capital": "元手（円）", "dip": "事前登録"},
#   "戻り値": {"res": "版の名前 → 指標と日の損益（_pnl）"}
# }
def run_full(series: dict, table: dict, capital: float, dip: dict) -> dict:
    symbols = list(series)
    slot = capital / len(symbols)
    axis = np.unique(np.concatenate([series[s]["days"] for s in symbols]))
    out: dict[str, dict] = {}
    for label, runs_fn in _variant_runners(series, table, slot, dip, symbols):
        runs, metrics = runs_fn()
        pnl = total_on_axis(axis, runs)
        years = np.array([(_EPOCH + dt.timedelta(days=int(d))).year for d in axis])
        by_year = {int(y): float(pnl[years == y].sum()) for y in np.unique(years)}
        out[label] = {
            "費用の後の円": metrics["net"],
            "実現した円": metrics["realized"],
            "含み損益の円": metrics["net"] - metrics["realized"],
            "最大の下落（円）": max_drawdown_jpy(pnl),
            "投入の合計（円）": capital,
            "買付回数": metrics["buys"],
            "買えなかった回": metrics["buy_failed"],
            "全部売った回数": metrics["sells"],
            "間隔不足で買わなかった回": metrics["gap_skips"],
            "資金を入れていた割合（保有の時価÷枠の平均）": metrics["held_ratio"],
            "保有のある日の割合": metrics["held_days_share"],
            "暦年ごとの円": by_year,
            "銘柄ごとの円": metrics["per_symbol"],
            "_pnl": pnl,
        }
    return out


# {
#   "責務": {"_variant_runners": "全期間の版と比べる相手の模擬を、名前と関数の組で並べる"},
#   "処理": ["版（N×D×目標）ごとに、銘柄の押し目模擬を全期間で走らせる関数を作る",
#     "比べる相手（一括・積立てのみ月次）の関数を作る"],
#   "引数": {"series": "銘柄の表", "table": "条件成立の表", "slot": "1銘柄の枠（円）",
#     "dip": "事前登録", "symbols": "銘柄の一覧"},
#   "戻り値": {"items": "(名前, 関数) の列。関数は (runs, 指標) を返す"}
# }
def _variant_runners(series, table, slot, dip, symbols):
    items = []
    for n in dip["lookbacks"]:
        for d in dip["drops"]:
            for t in dip["targets"]:
                label = f"押し・N{n}・下落{round(d * 100)}%・目標{round(t * 100)}%"
                items.append(
                    (label, _make_dip_runner(series, table[(n, d)], slot, dip, t, symbols))
                )
    items.append(("一括で持つ", _make_hold_runner(series, slot, symbols)))
    freq = dip["compare_freq"]
    items.append((f"積立てのみ・{freq}", _make_contrib_runner(series, slot, freq, symbols)))
    return items


# {
#   "責務": {"_make_dip_runner": "1版（N, D, 目標）の全期間の模擬を、銘柄ごとに走らせる関数を作る"},
#   "処理": ["銘柄ごとに simulate_dipbuy を全期間（開始0・終わりは最後）で走らせ、件数と円を合計する"],
#   "引数": {"series": "銘柄の表", "signals": "銘柄 → 条件成立の配列", "slot": "枠（円）",
#     "dip": "事前登録", "target": "利益の目標", "symbols": "銘柄の一覧"},
#   "戻り値": {"fn": "呼ぶと (runs, 指標の辞書) を返す関数"}
# }
def _make_dip_runner(series, signals, slot, dip, target, symbols):
    def fn():
        runs = []
        totals = {
            "net": 0.0,
            "realized": 0.0,
            "buys": 0,
            "buy_failed": 0,
            "sells": 0,
            "gap_skips": 0,
            "held_ratio": [],
            "held_days_share": [],
            "per_symbol": {},
        }
        for sym in symbols:
            s = series[sym]
            run = simulate_dipbuy(
                s["days"],
                s["opens"],
                s["closes"],
                signals[sym],
                slot=slot,
                cost=s["cost"],
                unit=s["unit"],
                target=target,
                buy_fraction=dip["buy_fraction"],
                min_gap_days=dip["min_gap_days"],
            )
            runs.append((s["days"], run))
            totals["net"] += run.net
            totals["realized"] += run.realized
            totals["buys"] += run.buys
            totals["buy_failed"] += run.buy_failed
            totals["sells"] += run.sells
            totals["gap_skips"] += run.gap_skips
            totals["held_ratio"].append(run.held_ratio)
            totals["held_days_share"].append(run.held_days_share)
            totals["per_symbol"][sym] = run.net
        totals["held_ratio"] = float(np.mean(totals["held_ratio"]))
        totals["held_days_share"] = float(np.mean(totals["held_days_share"]))
        return runs, totals

    return fn


# {
#   "責務": {"_make_hold_runner": "一括で持つ版（初日に枠の全額を買って売らない）の全期間の模擬を作る"},
#   "処理": ["銘柄ごとに simulate_symbol を、最初の日に枠の全額を入金して走らせる"],
#   "引数": {"series": "銘柄の表", "slot": "枠（円）", "symbols": "銘柄の一覧"},
#   "戻り値": {"fn": "呼ぶと (runs, 指標の辞書) を返す関数"}
# }
def _make_hold_runner(series, slot, symbols):
    def fn():
        return _simple_runner(series, slot, symbols, lambda s: np.array([0], dtype=np.int64), slot)

    return fn


# {
#   "責務": {"_make_contrib_runner": "積立てのみ（売らない）の版を、各月の最初の取引日に入金して作る"},
#   "処理": ["銘柄ごとに、積立ての日（月）を求め、枠を積立ての回数で等分して simulate_symbol で走らせる"],
#   "引数": {"series": "銘柄の表", "slot": "枠（円）", "freq": "積立ての頻度（monthly）", "symbols": "銘柄の一覧"},
#   "戻り値": {"fn": "呼ぶと (runs, 指標の辞書) を返す関数"}
# }
def _make_contrib_runner(series, slot, freq, symbols):
    def fn():
        return _simple_runner(
            series,
            slot,
            symbols,
            lambda s: contribution_days(s["days"], freq),
            None,
        )

    return fn


# {
#   "責務": {"_simple_runner": "売らない版（一括・積立て）を銘柄ごとに模擬し、指標をまとめる"},
#   "処理": [
#     "銘柄ごとに入金の位置を決め、1回の入金額（一括は枠の全額、積立ては枠÷回数）を決める",
#     "simulate_symbol を全期間で走らせ、費用の後の円と件数を合計する"
#   ],
#   "引数": {"series": "銘柄の表", "slot": "枠（円）", "symbols": "銘柄の一覧",
#     "cidx_fn": "銘柄 → 入金の位置の配列", "lump": "一括の額（積立てならNone）"},
#   "戻り値": {"runs": "(日, SymbolRun) の列", "metrics": "指標の辞書"}
# }
def _simple_runner(series, slot, symbols, cidx_fn, lump):
    runs = []
    totals = {
        "net": 0.0,
        "realized": 0.0,
        "buys": 0,
        "buy_failed": 0,
        "sells": 0,
        "gap_skips": 0,
        "held_ratio": [],
        "held_days_share": [],
        "per_symbol": {},
    }
    for sym in symbols:
        s = series[sym]
        cidx = cidx_fn(s)
        amount = slot if lump is not None else slot / len(cidx)
        run = simulate_symbol(
            s["days"],
            s["opens"],
            s["closes"],
            slot=slot,
            cost=s["cost"],
            unit=s["unit"],
            contrib_idx=cidx,
            amount=amount,
            target=None,
            stop=None,
        )
        runs.append((s["days"], run))
        net = run.final_value - run.invested
        totals["net"] += net
        totals["realized"] += run.realized
        totals["buys"] += run.buys
        totals["buy_failed"] += run.buy_failed
        totals["sells"] += run.sells
        totals["per_symbol"][sym] = net
    # 売らない版の「資金の割合」は、この版の報告の対象外（None）
    totals["held_ratio"] = None
    totals["held_days_share"] = None
    return runs, totals


# {
#   "責務": {"judge": "版ごとに、比べる相手2つとの日の損益の差の下限で合否を付ける"},
#   "処理": [
#     "差 = 版の日の損益 − 比べる相手の日の損益",
#     "20日ブロックの再標本で、差の平均の片側の下限を求める（Bonferroni: 8版×2相手＝16）",
#     "両方の下限が0より大きい版だけを合格とする"
#   ],
#   "引数": {"res": "run_full の結果", "measure": "[measure] の設定"},
#   "戻り値": {"verdicts": "版の名前 → 比べる相手ごとの平均と下限、合否"}
# }
def judge(res: dict, measure: dict, base_labels: list[str]) -> dict:
    m = measure["sell_versions"] * measure["comparisons"]
    alpha_adj = measure["alpha"] / m
    verdicts: dict[str, dict] = {}
    for label in res:
        if label in base_labels:
            continue
        cmp = {}
        for base in base_labels:
            diff = res[label]["_pnl"] - res[base]["_pnl"]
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
#   "責務": {"window_starts": "毎月1日の開始日のうち、365日の窓が end に収まるものを日の番号で返す"},
#   "処理": ["first から1か月ずつ進め、開始日＋窓の長さ ≦ end の日を集める"],
#   "引数": {"first": "最初の開始日（YYYY-MM-DD）", "end": "読む最後の日の次の日", "window_days": "窓の長さ"},
#   "戻り値": {"starts": "開始日の日番号の一覧"}
# }
def window_starts(first: str, end: str, window_days: int) -> list[int]:
    d = dt.date.fromisoformat(first)
    end_n = to_day_number(end)
    out = []
    while True:
        n = (d - _EPOCH).days
        if n + window_days > end_n:
            break
        out.append(n)
        m = d.month + 1
        y = d.year + (m - 1) // 12
        d = dt.date(y, (m - 1) % 12 + 1, 1)
    return out


# {
#   "責務": {"window_summary": "開始日ごとの365日の窓を、窓の中だけで模擬し直し、版と比べる相手の差を集計する"},
#   "処理": [
#     "窓の開始日に保存データが始まっている銘柄だけを使い、枠 = 元手 ÷ その銘柄数",
#     "押しの版は、窓の開始位置から終わりまでを simulate_dipbuy で模擬（条件は窓より前の履歴も使う）",
#     "比べる相手は窓の中で、一括（窓の最初の日に全額）と積立てのみ・monthly（窓の中の月初）",
#     "版の費用の後の円と相手の円の差を開始日ごとに取り、勝ちの割合・中央値・最悪を出す"
#   ],
#   "引数": {"series": "銘柄の表", "table": "条件成立の表", "capital": "元手（円）",
#     "dip": "事前登録", "versions": "版の名前 → (N, D, 目標) の一覧"},
#   "戻り値": {"summary": "版の名前 → 窓の集計（勝ちの割合・差の中央値・最悪・窓の件数）"}
# }
def window_summary(series, table, capital, dip, labels) -> dict:
    starts = window_starts(dip["starts"]["first"], dip["end"], dip["starts"]["window_days"])
    wd = dip["starts"]["window_days"]
    out: dict[str, dict] = {}
    per_version: dict[str, dict] = {}
    for label, (n, d, t) in labels.items():
        per_version[label] = {"net": [], "vs_hold": [], "vs_contrib": []}
    per_hold: list[float] = []
    per_contrib: list[float] = []
    for s0 in starts:
        universe = [sym for sym in series if series[sym]["days"][0] <= s0]
        if not universe:
            continue
        slot = capital / len(universe)
        for label, (n, d, t) in labels.items():
            net = 0.0
            for sym in universe:
                ser = series[sym]
                a = int(np.searchsorted(ser["days"], s0))
                b = int(np.searchsorted(ser["days"], s0 + wd))
                run = simulate_dipbuy(
                    ser["days"],
                    ser["opens"],
                    ser["closes"],
                    table[(n, d)][sym],
                    slot=slot,
                    cost=ser["cost"],
                    unit=ser["unit"],
                    target=t,
                    buy_fraction=dip["buy_fraction"],
                    min_gap_days=dip["min_gap_days"],
                    start=a,
                    end=b,
                )
                net += run.net
            per_version[label]["net"].append(net)
        hold = 0.0
        contrib = 0.0
        per_hold.append(0.0)
        per_contrib.append(0.0)
        for sym in universe:
            ser = series[sym]
            a = int(np.searchsorted(ser["days"], s0))
            b = int(np.searchsorted(ser["days"], s0 + wd))
            days_w = ser["days"][a:b]
            opens_w, closes_w = ser["opens"][a:b], ser["closes"][a:b]
            r_hold = simulate_symbol(
                days_w,
                opens_w,
                closes_w,
                slot=slot,
                cost=ser["cost"],
                unit=ser["unit"],
                contrib_idx=np.array([0], dtype=np.int64),
                amount=slot,
                target=None,
                stop=None,
            )
            hold += r_hold.final_value - r_hold.invested
            per_hold[-1] += r_hold.final_value - r_hold.invested
            cidx = contribution_days(days_w, dip["compare_freq"])
            r_c = simulate_symbol(
                days_w,
                opens_w,
                closes_w,
                slot=slot,
                cost=ser["cost"],
                unit=ser["unit"],
                contrib_idx=cidx,
                amount=slot / len(cidx),
                target=None,
                stop=None,
            )
            contrib += r_c.final_value - r_c.invested
            per_contrib[-1] += r_c.final_value - r_c.invested
        for label in labels:
            per_version[label]["vs_hold"].append(per_version[label]["net"][-1] - hold)
            per_version[label]["vs_contrib"].append(per_version[label]["net"][-1] - contrib)
    for label in labels:
        pv = per_version[label]
        vh = np.array(pv["vs_hold"], dtype=float)
        vc = np.array(pv["vs_contrib"], dtype=float)
        out[label] = {
            "窓の件数": int(len(vh)),
            "一括に勝った割合": float(np.mean(vh > 0)) if len(vh) else float("nan"),
            "積立てのみに勝った割合": float(np.mean(vc > 0)) if len(vc) else float("nan"),
            "一括との差の中央値（円）": float(np.median(vh)) if len(vh) else float("nan"),
            "積立てのみとの差の中央値（円）": float(np.median(vc)) if len(vc) else float("nan"),
            "一括との差の最悪（円）": float(vh.min()) if len(vh) else float("nan"),
            "積立てのみとの差の最悪（円）": float(vc.min()) if len(vc) else float("nan"),
            "窓の費用の後の円の中央値": float(np.median(pv["net"])) if pv["net"] else float("nan"),
            "窓の費用の後の円の最悪": float(np.min(pv["net"])) if pv["net"] else float("nan"),
            "窓の費用の後の円の最悪（元手に対する割合）": float(np.min(pv["net"])) / capital
            if pv["net"]
            else float("nan"),
        }
    # 比べる相手の窓の円（元本の損失の大きさの目安）
    ph = np.array(per_hold, dtype=float)
    pc = np.array(per_contrib, dtype=float)
    out["_比べる相手"] = {
        "一括で持つ: 窓の費用の後の円の中央値": float(np.median(ph)) if len(ph) else float("nan"),
        "一括で持つ: 窓の費用の後の円の最悪": float(ph.min()) if len(ph) else float("nan"),
        "積立てのみ・月次: 窓の費用の後の円の中央値": float(np.median(pc))
        if len(pc)
        else float("nan"),
        "積立てのみ・月次: 窓の費用の後の円の最悪": float(pc.min()) if len(pc) else float("nan"),
    }
    return out


# {
#   "責務": {"main": "事前登録の設定で暗号資産の押し目買い版を測り、結果のJSONを書く"},
#   "処理": [
#     "設定の版の数（N×D×目標）が sell_versions と一致するかを確かめる",
#     "銘柄の日足を作り、全期間の8版と比べる相手を走らせ、合否を付ける",
#     "開始日ごとの窓の集計を作り、JSONにする（日の損益の配列は除く）"
#   ],
#   "引数": {"argv": "コマンドライン引数（--out で出力先）"},
#   "戻り値": {"code": "0 は正常終了"},
#   "エラー": ["版の数が sell_versions と違う時は ValueError"]
# }
def main(argv: list[str] | None = None) -> int:
    global DATA
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument(
        "--data",
        type=Path,
        default=DATA_DEFAULT,
        help="fx_trader.sqlite3 のある場所（読み取り専用）",
    )
    args = ap.parse_args(argv)
    DATA = args.data
    cfg = load_config()
    dip = cfg["dip"]
    n_versions = len(dip["lookbacks"]) * len(dip["drops"]) * len(dip["targets"])
    if n_versions != dip["measure"]["sell_versions"]:
        raise ValueError(
            f"sell_versions({dip['measure']['sell_versions']}) が設定の版の数({n_versions})と違います"
        )
    series, excluded = build_series(cfg)
    table = signal_table(series, dip["lookbacks"], dip["drops"])
    res = run_full(series, table, dip["capital_jpy"], dip)
    base_labels = [f"一括で持つ", f"積立てのみ・{dip['compare_freq']}"]
    verdicts = judge(res, dip["measure"], base_labels)
    labels = {}
    for n in dip["lookbacks"]:
        for d in dip["drops"]:
            for t in dip["targets"]:
                labels[f"押し・N{n}・下落{round(d * 100)}%・目標{round(t * 100)}%"] = (n, d, t)
    summary = window_summary(series, table, dip["capital_jpy"], dip, labels)
    report = {
        "version": dip["version"],
        "registered": dip["registered"],
        "end": dip["end"],
        "価格の範囲": "価格のみ。配当・分配金は含まない",
        "銘柄": {
            s: {
                "始め": str(_EPOCH + dt.timedelta(days=int(v["days"][0]))),
                "終わり": str(_EPOCH + dt.timedelta(days=int(v["days"][-1]))),
                "日数": int(len(v["days"])),
                "往復の費用（割合）": 2 * v["cost"],
                "最小数量": v["unit"],
                "仮定の価格差": bool(v["spread_assumed"]),
                "現物の足の状況（報告のみ）": v["coverage"],
            }
            for s, v in series.items()
        },
        "除外": excluded,
        "版": {k: {kk: vv for kk, vv in v.items() if kk != "_pnl"} for k, v in res.items()},
        "合否": verdicts,
        "窓の集計（報告のみ。合否には使わない）": summary,
    }
    passed = sum(v["合格"] for v in verdicts.values())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=float), encoding="utf-8"
    )
    print(f"crypto: 銘柄{len(series)} 版{len(verdicts)} 合格{passed}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
