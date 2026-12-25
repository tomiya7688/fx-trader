# {
#   "責務": {"trend_equity_daily_run": "株・ETFの日足で、費用の門を付けた流れの取引（版1）を、市場ごとに1口座で測り、事前登録（config/trend_duration.toml の [trade_equity_daily]）の合否を付ける"},
#   "処理": [
#     "[trade_equity_daily] と [equity_daily.markets] を読む。日本と米国は別の口座（元手10万円、同時1銘柄、レバレッジなし）",
#     "銘柄の日足を2026-08-29より前だけ読み（読み取りのみ）、米国株は円換算に DEXJPUS を使う",
#     "門の取引: 余白が最大の候補を、単元が買える時だけ翌日の寄りで建て、保有の後の寄りで決済する",
#     "帰無: 門の取引を同じ銘柄・保有のまま shift_bars 日ずらす（買えない取引は落として件数を記録）",
#     "買って持つだけ: 同じ期間に、単元が買える銘柄を均等に割って買い、最後の日の引けで売る",
#     "市場ごとに日の損益を作り、G1・G2・G3 の区間を Bonferroni 補正（K=6）で出し、合否を付けて書き出す"
#   ],
#   "補足": [
#     "条件の正本: config/trend_duration.toml の [trade_equity_daily]。費用・単元: config/scoreboard.toml の [equity_daily.markets]（未確認の仮の値）",
#     "入力: F:/fx_trader/data の yahoo_aux.sqlite3 と external.sqlite3（読み取り専用）",
#     "実行: .venv/Scripts/python.exe scripts/research/trend_equity_daily_run.py --out results/trend_duration/trade_equity_v1.json"
#   ]
# }
from __future__ import annotations

import argparse
import datetime as dt
import json
import tomllib
from pathlib import Path

import numpy as np

from equity_daily_run import load_daily, load_usdjpy, round_trip_cost
from fx_trader.predict.equity_units import (
    load_split_events,
    load_unit_factors,
    lot_base_for,
    min_unit_by_day,
)
from fx_trader.predict.trend_duration import TrendConfig
from fx_trader.predict.trend_equity_trade import (
    SymbolBars,
    build_panel,
    buy_and_hold_daily,
    buy_and_hold_equal_daily,
    daily_book,
    shifted_book,
    simulate_book,
    simulate_book_slots,
)
from fx_trader.predict.trend_trade import block_interval

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "config" / "trend_duration.toml"
SCOREBOARD = REPO / "config" / "scoreboard.toml"
DATA = Path("F:/fx_trader/data")
OUT = REPO / "results" / "trend_duration" / "trade_equity_v1.json"
OUT_V2 = REPO / "results" / "trend_duration" / "trade_equity_v2.json"
EPOCH_ORDINAL = dt.date(1970, 1, 1).toordinal()


# {
#   "責務": {"to_day_number": "ISO の日付を、UTC の日の番号（1970-01-01 からの日数）にする"},
#   "引数": {"day": "YYYY-MM-DD"},
#   "戻り値": {"n": "日の番号"}
# }
def to_day_number(day: str) -> int:
    return dt.date.fromisoformat(day).toordinal() - EPOCH_ORDINAL


# {
#   "責務": {"fx_on_days": "為替の日付と値から、指定の日の番号ごとに、その日以前で最後の値を返す"},
#   "処理": ["為替の日付を日の番号にし、指定の日の番号で二分探索して直前の値を取る"],
#   "引数": {"fx_days": "為替の日付のリスト", "fx_vals": "為替の値", "days": "求める日の番号の配列"},
#   "戻り値": {"fx": "日ごとの円/ドル（前の値がない日は NaN）"}
# }
def fx_on_days(fx_days: list[str], fx_vals: np.ndarray, days: np.ndarray) -> np.ndarray:
    fd = np.array([to_day_number(d) for d in fx_days], dtype=np.int64)
    idx = np.searchsorted(fd, days, side="right") - 1
    out = np.full(len(days), np.nan)
    ok = idx >= 0
    out[ok] = fx_vals[idx[ok]]
    return out


# {
#   "責務": {"load_market": "市場の銘柄の日足を読み、SymbolBars の表にする"},
#   "処理": ["銘柄ごとに load_daily で読み（end より前だけ）、日の番号にする"],
#   "引数": {"market": "[equity_daily.markets.<市場>] の設定", "end": "読む最後の日の次の日", "db": "yahoo_aux.sqlite3 のパス"},
#   "戻り値": {"bars": "銘柄 → SymbolBars（設定の順）"}
# }
def load_market(market: dict, end: str, db: Path) -> dict[str, SymbolBars]:
    bars: dict[str, SymbolBars] = {}
    for symbol in market["symbols"]:
        days, opens, closes = load_daily(db, symbol, market["start"], end)
        nums = np.array([to_day_number(d) for d in days], dtype=np.int64)
        bars[symbol] = SymbolBars(days=nums, opens=opens, closes=closes)
    return bars


# {
#   "責務": {"first_valid": "寄値が有限な最初の位置を返す"},
#   "引数": {"values": "寄値の列（和集合の軸）"},
#   "戻り値": {"i": "最初の位置（無い時は長さ）"}
# }
def first_valid(values: np.ndarray) -> int:
    ok = np.flatnonzero(np.isfinite(values))
    return int(ok[0]) if ok.size else len(values)


# {
#   "責務": {"verdict": "事前登録の合否を付ける（件数が足りなければ件数不足、区間の下限が全て0超で合格）"},
#   "引数": {"lowers": "区間の下限の列", "n": "決済件数", "blocks": "取引のあるブロック数", "min_n": "最小の件数", "min_blocks": "最小のブロック数"},
#   "戻り値": {"v": "件数不足・合格・不合格のいずれか"}
# }
def verdict(lowers: list[float], n: int, blocks: int, min_n: int, min_blocks: int) -> str:
    if n < min_n or blocks < min_blocks:
        return "件数不足"
    return "合格" if all(x > 0 for x in lowers) else "不合格"


# {
#   "責務": {"run_market": "1市場の口座を、門の取引・帰無・買って持つだけで測り、日ごとの損益と件数を返す"},
#   "処理": [
#     "銘柄の日足を、和集合の軸に揃えた判断の表にする（余白は往復の費用を引いた値）",
#     "判断を始める日は、全銘柄に寄値が出そろった日",
#     "門の取引・帰無・買って持つだけを作り、決済日ごとの費用の後の円の列にする"
#   ],
#   "引数": {"name": "市場名", "market": "市場の設定", "bars": "銘柄 → SymbolBars", "fx_by_day": "和集合の軸の日の番号 → 円/通貨", "tcfg": "流れの固定値", "tv": "[trade_equity_daily] の設定", "pot": "市場の口座の元手（円）", "split_events": "銘柄 → 分割の列（日, 比）。無ければ None", "split_unresolved": "比が未確認の銘柄。無ければ None", "unit_factors": "銘柄 → 調整の倍率。無ければ None"},
#   "戻り値": {"res": "市場の結果の辞書（取引・日の列・件数）"}
# }
def run_market(
    name: str,
    market: dict,
    bars: dict[str, SymbolBars],
    fx_by_day,
    tcfg: TrendConfig,
    tv: dict,
    pot: float,
    split_events: dict | None = None,
    split_unresolved: list[str] | None = None,
    unit_factors: dict[str, float] | None = None,
) -> dict:
    rt = round_trip_cost(market)
    cost_bp = rt * 1e4
    panel = build_panel(bars, tcfg, tv["min_ref"], cost_bp)
    fx = fx_by_day(panel.days)
    start = max(first_valid(panel.opens[s]) for s in bars)
    n_days = len(panel.days) - start
    stats: dict = {}
    # 分割の前の日の最小数量は、調整後の株数で比の分だけ多い（建てる日の値を使う）
    events = split_events or {}
    unresolved = set(split_unresolved or [])
    factors = unit_factors or {}
    if "slots" in tv:
        # 版2: 固定の枠（元手÷枠数）に分け、1株単位で建てる。買って持つだけは全銘柄の等配分
        base = float(tv["unit_shares"])
        lot = {
            s: min_unit_by_day(panel.days, base, events.get(s, []), factors.get(s, 1.0))
            for s in bars
        }
        slot_pot = pot / tv["slots"]
        trades = simulate_book_slots(panel, pot, tv["slots"], fx, rt, start, lot, stats)
        moved, dropped = shifted_book(trades, panel, lot, slot_pot, fx, rt, tv["shift_bars"])
        b = buy_and_hold_equal_daily(panel, pot, fx, rt, start, lot)
    else:
        # 版1: 同時1銘柄、元手の全額、単元（市場の設定）
        # 単元の上書き（銘柄ごとの口数。例: 1321.T は1口）。無い銘柄は市場の単元のまま
        overrides = {s: float(v) for s, v in market.get("lot_overrides", {}).items()}
        lot = {
            s: min_unit_by_day(
                panel.days,
                lot_base_for(s, float(market["lot"]), overrides),
                events.get(s, []),
                factors.get(s, 1.0),
            )
            for s in bars
        }
        trades = simulate_book(panel, lot, pot, fx, rt, start=start, stats=stats)
        moved, dropped = shifted_book(trades, panel, lot, pot, fx, rt, shift=tv["shift_bars"])
        b = buy_and_hold_daily(panel, lot, pot, fx, rt, start)
    g = daily_book(trades, start, n_days)
    nl = daily_book(moved, start, n_days)
    return {
        "name": name,
        "start_pos": start,
        "start": dt.date.fromordinal(int(panel.days[start]) + EPOCH_ORDINAL).isoformat(),
        "end_last": dt.date.fromordinal(int(panel.days[-1]) + EPOCH_ORDINAL).isoformat(),
        "trades": trades,
        "moved": moved,
        "dropped": dropped,
        "stats": stats,
        "g": g,
        "nl": nl,
        "b": b,
        "n_days": n_days,
        "rt": rt,
        "last_close_yen_per_lot": {
            s: float(panel.closes[s][-1] * fx[-1] * lot[s][-1]) for s in bars
        },
        "単位の未確認": sorted(s for s in bars if s in unresolved),
    }


# {
#   "責務": {"summarize": "1市場の結果から、件数・円・検定の区間・合否の表を作る"},
#   "処理": [
#     "G1=門、G2=門−帰無、G3=門−買って持つだけ の日の差を作り、時間ブロック（20日）の区間を Bonferroni 補正で出す",
#     "決済件数と取引のあるブロック数から合否を付ける"
#   ],
#   "引数": {"res": "run_market の結果", "tv": "[trade_equity_daily] の設定", "K": "多重性"},
#   "戻り値": {"out": "JSON に書く市場ごとの辞書"}
# }
def summarize(res: dict, tv: dict, K: int) -> dict:
    trades = res["trades"]
    n_days = res["n_days"]
    block = np.arange(n_days) // tv["block_days"]
    tests = {
        "G1_門の平均": res["g"],
        "G2_門マイナス帰無": res["g"] - res["nl"],
        "G3_門マイナス買って持つだけ": res["g"] - res["b"],
    }
    adj = tv["alpha"] / K
    boot = {
        k: block_interval(v, block, tv["bootstrap_n"], tv["bootstrap_seed"], adj)
        for k, v in tests.items()
    }
    exit_blocks = {(t.exit - res["start_pos"]) // tv["block_days"] for t in trades}
    lowers = [boot[k]["lower"] for k in tests]
    return {
        "市場": res["name"],
        "期間": {"開始": res["start"], "最後": res["end_last"], "日数": n_days},
        "単位の未確認": res["単位の未確認"],
        "件数": {
            "決済件数": len(trades),
            "取引のあるブロック数": len(exit_blocks),
            "帰無の落とした件数": res["dropped"],
            "候補の日の内訳": res["stats"],
        },
        "円": {
            "粗い損益": float(sum(t.gross_jpy for t in trades)),
            "費用": float(sum(t.cost_jpy for t in trades)),
            "費用の後": float(sum(t.net_jpy for t in trades)),
            "帰無の費用の後": float(sum(t.net_jpy for t in res["moved"])),
            "買って持つだけの費用の後": float(res["b"].sum()),
        },
        "検定": boot,
        "判定": verdict(lowers, len(trades), len(exit_blocks), tv["min_n"], tv["min_blocks"]),
        "往復の費用の割合": res["rt"],
        "1単元の円（最後の終値・概算）": res["last_close_yen_per_lot"],
    }


# {
#   "責務": {"main": "株・ETFの日足の取引（版1）を市場ごとに測り、結果のJSONを書く"},
#   "処理": [
#     "設定を読み、日本と米国を別の口座（元手10万円）で run_market する",
#     "市場ごとに summarize して、判定を付けたJSONを書く"
#   ],
#   "引数": {"argv": "コマンドライン引数（None なら sys.argv）"},
#   "戻り値": {"code": "終了コード（0）"}
# }
def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=None)
    p.add_argument(
        "--section",
        default="trade_equity_daily",
        help="[trade_equity_daily] か [trade_equity_daily_v2]",
    )
    p.add_argument("--config", type=Path, default=CONFIG)
    p.add_argument("--scoreboard", type=Path, default=SCOREBOARD)
    p.add_argument("--data-dir", type=Path, default=DATA)
    args = p.parse_args(argv)

    cfgf = tomllib.loads(args.config.read_text(encoding="utf-8"))
    tv = cfgf[args.section]
    if args.out is None:
        args.out = OUT_V2 if args.section.endswith("_v2") else OUT
    board = tomllib.loads(args.scoreboard.read_text(encoding="utf-8"))["equity_daily"]
    tcfg = TrendConfig(
        lag=tv["lag"],
        scale_window=tv["scale_window"],
        horizon=tv["horizon"],
        rho=tv["rho"],
        band=tv["band"],
        min_ref=tv["min_ref"],
        cap=tv["cap"],
    )
    end = tv["end"]
    yahoo = args.data_dir / "yahoo_aux.sqlite3"
    fx_days, fx_vals = load_usdjpy(args.data_dir / "external.sqlite3", end)
    pot = tv["capital_jpy"]

    # 分割の表(取得の日に保存)。end より前の分割だけを読む。保留期間に分割がある銘柄は未確認になる
    split_events, split_unresolved = load_split_events(
        REPO / "config" / "equity_splits.json", end, to_day_number
    )
    unit_factors = load_unit_factors(REPO / "config" / "equity_splits.json")
    markets_out: dict[str, dict] = {}
    for name in tv["markets"]:
        market = board["markets"][name]
        bars = load_market(market, end, yahoo)
        if market["currency"] == "JPY":

            def fx_by_day(days: np.ndarray) -> np.ndarray:
                return np.ones(len(days))

        else:

            def fx_by_day(days: np.ndarray) -> np.ndarray:
                return fx_on_days(fx_days, fx_vals, days)

        res = run_market(
            name,
            market,
            bars,
            fx_by_day,
            tcfg,
            tv,
            pot,
            split_events,
            split_unresolved,
            unit_factors,
        )
        markets_out[name] = summarize(res, tv, tv["K"])

    result = {
        "version": tv["version"],
        "registered": tv["registered"],
        "元手円（市場ごとの口座）": pot,
        "同時に建てる数": tv.get("slots", tv.get("max_open")),
        "帰無のずらし（営業日）": tv["shift_bars"],
        "多重性K": tv["K"],
        "市場": markets_out,
        "未計上": [
            "スワップ（持ち越しの受け払い）",
            "為替の滑り（0の仮定）",
            "円換算の時点（建ては判断日の為替、決済は決済の前日の為替）",
        ],
        "注意": "版1は事前登録の版。合格しても前向きの候補とだけ書く。費用・単元は未確認の仮の値",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=float), encoding="utf-8"
    )
    for name, m in markets_out.items():
        print(name, m["判定"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
