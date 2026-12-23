"""足ごとの値幅と往復費用から、損益分岐の的中率と仮定の円を出す。

設計: docs/verification/20261223-bar-cost-breakeven.md
発見期間だけを読み取り専用で読む。的中率0.52と0.55は仮定で、予想できるという意味ではない。
結果: results/discovery/bar_cost_breakeven.json
"""

import argparse
import datetime as dt
import json
import sqlite3
import tomllib
from pathlib import Path

import numpy as np

from fx_trader.costs.canonical import CostModel, load_cost_model, load_fx_cost_model
from fx_trader.predict import accuracy_stage_a as sa
from fx_trader.predict.accuracy_stage_a_data import frame_bars
from fx_trader.predict.series import load_series
from fx_trader.storage import Store
from fx_trader.trading.stage_a_split import discovery_end_ms

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "discovery" / "bar_cost_breakeven.json"
_DAY_MS = 86_400_000
# 足の長さ(ms)。穴の判定に使う
FRAMES = {
    "1m": 60_000, "5m": 300_000, "15m": 900_000, "1h": 3_600_000, "4h": 14_400_000,
    "12h": 43_200_000, "1d": _DAY_MS, "1w": 7 * _DAY_MS,
}  # fmt: skip
CAPITAL_JPY = 100_000
ASSUMED_P = (0.52, 0.55)
# 為替の最小数量(config/forced_flows.toml の値。公式では未確認)
FX_CONFIG = "forced_flows.toml"


# {
#   "責務": {"check_discovery": "発見期間の外の行が混じっていたら止める"},
#   "処理": ["時刻の最大が終わり以上なら例外"],
#   "引数": {"ts_ms": "足の開始時刻の配列", "end_ms": "発見期間の終わり(含まない)"},
#   "戻り値": [],
#   "エラー": ["境界以後の行がある時(ValueError)"]
# }
def check_discovery(ts_ms, end_ms: int) -> None:
    t = np.asarray(ts_ms)
    if t.size and int(t.max()) >= end_ms:
        raise ValueError("発見期間の外の行が混じっています")


# {
#   "責務": {"next_bar_moves": "各足の終わりで建て、次の足の終わりで返す時の時刻・保有・値幅を出す"},
#   "処理": [
#     "隣り合う足の終値の対数の変化の絶対値をbpにする",
#     "間隔が4日と足の長さの1.5倍の大きい方を超える組は、データの穴として捨てる"
#   ],
#   "引数": {"t_end": "足の終わり(ms)の昇順", "close": "終値", "frame_ms": "足の長さ(ms)"},
#   "戻り値": ["建てる時刻(ms)", "保有(ms)", "絶対値幅(bp)"]
# }
def next_bar_moves(t_end, close, frame_ms: int):
    t = np.asarray(t_end, dtype=np.int64)
    move = np.abs(np.diff(np.log(np.asarray(close, dtype=np.float64)))) * 1e4
    hold = np.diff(t)
    keep = hold <= max(4 * _DAY_MS, int(1.5 * frame_ms))
    return t[:-1][keep], hold[keep], move[keep]


# {
#   "責務": {"summarize": "1組の値幅と費用から、損益分岐の的中率と仮定の1年の円を出す"},
#   "処理": [
#     "費用は正本の模型の表を1行ごとに引き、平均する(建玉10万円)",
#     "p* = 0.5 + 平均費用 / (2 × 平均絶対値幅)",
#     "1回の期待 = (2p-1)×平均絶対値幅 - 平均費用。1年の取引数は実数を期間の年数で割る",
#     "保有がちょうど足の長さの組の割合(exact_next_share)を出し、疎な系列を見分ける"
#   ],
#   "引数": {
#     "symbol": "費用の表の銘柄", "venue": "gmo_leverageかgmo_fx", "entry": "建てる時刻(ms)",
#     "hold": "保有(ms)", "move": "絶対値幅(bp)", "model": "費用の模型",
#     "frame_ms": "足の長さ(ms)"
#   },
#   "戻り値": ["指標の辞書"]
# }
def summarize(symbol: str, venue: str, entry, hold, move, model: CostModel, frame_ms: int) -> dict:
    n = len(move)
    names = [symbol] * n
    costs = {q: model.table(names, entry, hold, CAPITAL_JPY, venue, q) for q in ("median", "p75")}
    base = costs["median"]
    cost = float(base["total_bp"].mean())
    mean = float(np.mean(move))
    years = (int(entry[-1] + hold[-1]) - int(entry[0])) / (365.25 * _DAY_MS)
    per_year = n / years
    p_star = 0.5 + cost / (2 * mean) if mean > 0 else float("inf")
    return {
        "n": int(n),
        "exact_next_share": float(np.mean(np.asarray(hold) == frame_ms)),
        "years": years,
        "trades_per_year": per_year,
        "mean_abs_bp": mean,
        "median_abs_bp": float(np.median(move)),
        "cost_bp": cost,
        "cost_p75_bp": float(costs["p75"]["total_bp"].mean()),
        "carry_bp": float(base["carry_bp"].mean()),
        "p_star": p_star,
        "reachable": bool(p_star < 1.0),
        "yen_per_year": {
            str(p): ((2 * p - 1) * mean - cost) / 1e4 * CAPITAL_JPY * per_year for p in ASSUMED_P
        },
        "assumed_flags": [
            k for k in base.columns if k.endswith("_assumed") and bool(base[k].any())
        ],
    }


# {
#   "責務": {"min_order": "最小数量の円の額と、元手10万円(1倍)で建てられるかを返す"},
#   "引数": {"price_jpy": "1単位の円の価格", "min_units": "最小の数量"},
#   "戻り値": ["min_order_jpyとaffordableの辞書"]
# }
def min_order(price_jpy: float, min_units: float) -> dict:
    value = price_jpy * min_units
    return {"min_order_jpy": value, "affordable": bool(value <= CAPITAL_JPY)}


# {
#   "責務": {"measure_symbol": "1銘柄の発見期間の1分足を読み、全部の足の指標を出す"},
#   "処理": [
#     "[資産の期間の始め, 発見期間の終わり) だけを読み、中値(約定は約定価格)にする",
#     "段階Aと同じ frame_bars で足を作り、次の足の値幅と費用を集計する"
#   ],
#   "引数": {
#     "store": "読み取り専用のStore", "asset": "fx|crypto", "source": "取得元",
#     "symbol": "保存先の銘柄", "cost_symbol": "費用の表の銘柄", "model": "費用の模型"
#   },
#   "戻り値": ["frames(足ごとの指標)、first、last、last_close。行がなければNone"]
# }
def measure_symbol(store, asset, source, symbol, cost_symbol, model) -> dict | None:
    end = discovery_end_ms(asset)
    series = load_series(
        store, source, symbol, sa.period_start_ms(asset), end, assumed_spread=lambda _ts: 0.0
    )
    if len(series.ts_ms) == 0:
        return None
    check_discovery(series.ts_ms, end)
    venue = "gmo_fx" if asset == "fx" else "gmo_leverage"
    frames = {}
    for name, frame_ms in FRAMES.items():
        bars = frame_bars(series, name)
        entry, hold, move = next_bar_moves(bars["t_end"], bars["c"], frame_ms)
        if len(move):
            frames[name] = summarize(cost_symbol, venue, entry, hold, move, model, frame_ms)

    def day(ms):
        return str(dt.datetime.fromtimestamp(int(ms) / 1000, dt.UTC).date())

    return {
        "frames": frames,
        "first": day(series.ts_ms[0]),
        "last": day(series.ts_ms[-1]),
        "last_close": float(series.close[-1]),
    }


# {
#   "責務": {"_read": "読み取りを1回だけやり直し、だめなら理由を返す"},
#   "処理": ["失敗(SQLiteかOSのエラー)は同じ読み取りをもう1回だけ行う"],
#   "引数": {"db": "SQLiteのパス", "args": "measure_symbolのstoreより後の引数"},
#   "戻り値": ["結果", "やり直しを含むエラーの文の一覧"]
# }
def _read(db: str, args: tuple):
    errors = []
    for _ in range(2):
        try:
            with Store.read_only(Path(db)) as store:
                return measure_symbol(store, *args), errors
        except (sqlite3.Error, OSError) as error:
            errors.append(f"{type(error).__name__}: {error}")
    return None, errors


# {
#   "責務": {"run": "全銘柄を1つずつ測り、結果をJSONにする"},
#   "処理": [
#     "為替はfxcm、暗号資産はgmo_cryptoの_JPY、なければ現物で代用して印を付ける",
#     "データのない銘柄は no_data にする",
#     "最小注文を円にする。為替の外貨建ては EUR_JPY の終値で換算する",
#     "1銘柄ごとに書き出し、途中の停止でも残す"
#   ],
#   "引数": {"db": "SQLiteのパス", "out": "出力先"},
#   "戻り値": ["結果の辞書"]
# }
def run(db: str, out: Path) -> dict:
    def read_config(name):
        return tomllib.loads((ROOT / "config" / name).read_text(encoding="utf-8"))

    symbols = read_config("gmo_symbols.toml")
    fx_units = read_config(FX_CONFIG)["money"]["min_units"]
    models = {"fx": load_fx_cost_model(), "crypto": load_cost_model()}
    result = {
        "note": "発見期間だけ。的中率0.52と0.55は仮定で、予想できる根拠はない",
        "capital_jpy": CAPITAL_JPY,
        "discovery_end_ms": {a: discovery_end_ms(a) for a in ("fx", "crypto")},
        "symbols": [],
    }
    fx_closes = {}
    # EUR_JPYの終値はEUR_USDの円換算に使うので、FXは最後に最小注文を付ける
    jobs = [("fx", "fxcm", s, s) for s in symbols["fx_fee_oneway_bp"]]
    jobs += [("crypto", "gmo_crypto", f"{s}_JPY", s) for s in symbols["fee_oneway_bp"]]
    out.parent.mkdir(parents=True, exist_ok=True)
    for asset, source, stored, cost_symbol in jobs:
        data, errors = _read(db, (asset, source, stored, cost_symbol, models[asset]))
        proxy = False
        if data is None and not errors and asset == "crypto":
            data, errors = _read(db, (asset, source, cost_symbol, cost_symbol, models[asset]))
            stored, proxy = cost_symbol, data is not None
        row = {"asset": asset, "symbol": cost_symbol, "stored_symbol": stored}
        row["spot_proxy"] = proxy
        if errors:
            row["read_errors"] = errors
        if data is None:
            row["status"] = "read_error" if errors else "no_data"
        else:
            row |= {"status": "ok"} | data
            if asset == "fx":
                fx_closes[cost_symbol] = data["last_close"]
            else:
                units = symbols["min_units"][cost_symbol]
                row |= min_order(data["last_close"], units)
        result["symbols"].append(row)
        if asset == "fx" and len(fx_closes):
            _fx_min_order(result["symbols"], fx_closes, fx_units)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        print(cost_symbol, row["status"], flush=True)
    return result


# {
#   "責務": {"_fx_min_order": "為替の最小注文の円の額を付ける"},
#   "処理": [
#     "円で建つ組は終値をそのまま使う",
#     "基軸通貨の対円の終値がある組は、その値で換算する。なければ付けない"
#   ],
#   "引数": {"rows": "銘柄の行", "closes": "銘柄→終値", "units": "最小の数量"},
#   "戻り値": []
# }
def _fx_min_order(rows: list, closes: dict, units: float) -> None:
    for row in rows:
        if row["asset"] != "fx" or row["status"] != "ok":
            continue
        base, quote = row["symbol"].split("_")
        price = closes[row["symbol"]] if quote == "JPY" else closes.get(f"{base}_JPY")
        if price is not None:
            row |= min_order(price, units)


# {
#   "責務": {"main": "引数を読んで測定する"},
#   "引数": {},
#   "戻り値": ["終了コード。読み取りエラーが残れば1"]
# }
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", required=True)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    result = run(a.db, a.out)
    return 1 if any(r["status"] == "read_error" for r in result["symbols"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
